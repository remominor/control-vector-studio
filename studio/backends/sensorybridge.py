from dataclasses import dataclass, field
from uuid import uuid4

from fastapi import HTTPException
from pydantic import BaseModel, FiniteFloat, StrictInt, field_validator

from studio.backends.base import Backend, Update, UpstreamError


class Sense(BaseModel):
    name: str
    il_start: StrictInt
    il_end: StrictInt


class BridgeStatus(BaseModel):
    worker_id: str
    model_id: str
    context: str | None
    loaded_senses: list[str]
    sense_details: list[Sense]
    ambient: dict[str, FiniteFloat]
    ambient_revision: StrictInt
    uploaded_revision: StrictInt | None
    last_cvec_rc: StrictInt | None
    # pending, applied, unchanged, or failed on the patched listener; absent on an older one.
    upload_state: str | None = None

    @field_validator("sense_details")
    @classmethod
    def unique_senses(cls, senses):
        if len({sense.name for sense in senses}) != len(senses) or any(not sense.name for sense in senses):
            raise ValueError("Invalid sense names")
        return sorted(senses, key=lambda sense: sense.name)

    @property
    def identity(self):
        return self.worker_id, self.context


@dataclass
class BridgeState:
    identity: tuple | None = None
    managed: dict[str, int] = field(default_factory=dict)
    uncertain: bool = False

    def reconcile(self, data):
        if self.identity != data.identity:
            self.identity = data.identity
            self.managed.clear()
        for name, strength in list(self.managed.items()):
            if abs(data.ambient.get(name, 0) - strength / 100) > 0.00001:
                del self.managed[name]


class SensoryBridge(Backend):
    """Persistent ambient steering over the restricted SensoryBridge listener."""

    def __init__(self, settings, client, bridge, shared):
        super().__init__(settings, client)
        self.bridge = bridge
        self.shared = shared
        self.revision = uuid4().hex
        self.observed = None

    async def bridge_request(self, method, path, **kwargs):
        return await self.request_json(self.bridge, "SensoryBridge", method, path, timeout=10, **kwargs)

    async def inventory(self):
        raw = await self.bridge_request("GET", "/status")
        try:
            status = BridgeStatus.model_validate(raw)
        except ValueError as exc:
            raise UpstreamError("SensoryBridge returned invalid status or lacks the authenticated listener.") from exc
        if status.model_id != self.settings.model:
            raise UpstreamError("The SensoryBridge listener belongs to a different model.")
        return status

    def snapshot(self, status, data=None, message=None):
        managed = self.shared.managed
        axes, strengths, reset = [], {}, {}
        evidence = None
        if data is not None and data.context is not None:
            self.shared.reconcile(data)
            for sense in data.sense_details:
                value = data.ambient.get(sense.name, 0)
                strength = round(value * 100)
                external = bool(value) and sense.name not in managed
                axes.append({
                    "key": sense.name, "label": sense.name,
                    "left": "Negative", "right": "Positive", "min": -200, "max": 200,
                    "missing": [], "read_only": external,
                    "layers": [sense.il_start, sense.il_end],
                })
                strengths[sense.name] = strength
                reset[sense.name] = strength if external else 0
            if data.upload_state == "failed" or data.last_cvec_rc not in (0, None):
                evidence = "The inference hook refused the upload. It retries with a backoff."
            elif data.upload_state == "unchanged":
                evidence = "The inference hook already holds the requested vector mix."
            elif data.uploaded_revision == data.ambient_revision:
                evidence = "The inference hook confirmed the vector upload."
            elif data.ambient_revision or data.ambient:
                evidence = "Bridge setting confirmed. Waiting for an inference upload."

        fingerprint = (
            status,
            None if data is None else (data.identity, data.ambient_revision, data.upload_state, tuple(sorted(data.ambient.items())), tuple(
                (sense.name, sense.il_start, sense.il_end) for sense in data.sense_details
            )),
            self.shared.uncertain,
        )
        if fingerprint != self.observed:
            self.observed = fingerprint
            self.revision = uuid4().hex
        return {
            "model": self.settings.model, "backend": self.settings.backend, "status": status,
            "axes": axes, "strengths": strengths, "reset_strengths": reset, "evidence": evidence,
            "preset_strengths": {name: strengths[name] for name in managed if name in strengths},
            "revision": self.revision, "conflict": False, "multi_axis": True,
            "uncertain": self.shared.uncertain, "message": message,
        }

    async def adopt(self, revision: str):
        """Claim ownership of ambient settings that were set outside Studio.

        Nothing is written to the engine. Adoption only lifts the read-only guard, so the operator
        can edit these senses or clear them with Reset; Studio keeps refusing to overwrite a setting
        it does not own until this is done deliberately.
        """
        if self.shared.uncertain:
            raise HTTPException(409, "Refresh to reconcile the previous update.")
        if await self.model_status() != "loaded":
            self.snapshot("unloaded")
            raise HTTPException(409, "Orthia is no longer loaded. Connect before adopting steering.")
        data = await self.inventory()
        current = self.snapshot("loaded" if data.context else "available", data)
        if not data.context or current["revision"] != revision:
            raise HTTPException(409, "The worker or steering changed. Refresh and try again.")
        strengths = current["strengths"]
        adopted = {
            name: strength for name, strength in strengths.items()
            if strength and name not in self.shared.managed
        }
        self.shared.managed.update(adopted)
        self.observed = None
        refreshed = await self.inventory()
        if refreshed.identity != data.identity:
            raise HTTPException(409, "The worker changed. Refresh and try again.")
        label = "setting" if len(adopted) == 1 else "settings"
        return self.snapshot(
            "loaded", refreshed,
            f"Studio now manages {len(adopted)} ambient {label} set outside it. Reset clears them.",
        )

    async def warm_up(self):
        await self.request("POST", "/v1/chat/completions", json={
            "model": self.settings.model,
            "messages": [{"role": "user", "content": "Reply with OK."}],
            "max_tokens": 1, "stream": False,
        })

    async def read(self, *, connect=False):
        status = await self.model_status()
        if status == "missing" or (status != "loaded" and not connect):
            return self.snapshot(status)
        if status != "loaded":
            await self.warm_up()
            data = await self.inventory()
        else:
            data = await self.inventory()
            if not data.context and connect:
                await self.warm_up()
                data = await self.inventory()
        self.shared.uncertain = False
        if not data.context:
            return self.snapshot("available", data, "Connect to let Orthia observe an inference context.")
        return self.snapshot("loaded", data)

    async def update(self, update: Update):
        if self.shared.uncertain:
            raise HTTPException(409, "Refresh to reconcile the previous update.")
        if await self.model_status() != "loaded":
            self.snapshot("unloaded")
            raise HTTPException(409, "Orthia is no longer loaded. Connect before editing.")
        data = await self.inventory()
        current = self.snapshot("loaded" if data.context else "available", data)
        if not data.context or current["revision"] != update.revision:
            raise HTTPException(409, "The worker or steering changed. Refresh and try again.")
        strengths = current["strengths"]
        if update.strengths.keys() != strengths.keys():
            raise HTTPException(422, "Send the current inventory when updating ambient steering.")
        changes = {name: value for name, value in update.strengths.items() if value != strengths[name]}
        if any(abs(value) > 200 or value % 5 for value in changes.values()):
            raise HTTPException(422, "Set ambient strength from −200 to 200 in steps of five.")
        managed = self.shared.managed
        if any(data.ambient.get(name, 0) and name not in managed for name in changes):
            raise HTTPException(409, "Studio cannot overwrite an ambient setting from another client.")

        revision = data.ambient_revision
        try:
            for name, value in changes.items():
                result = await self.bridge_request("POST", "/ambient", json={
                    "sense": name, "strength": value / 100, "worker_id": data.worker_id,
                    "context": data.context, "expected_revision": revision,
                })
                revision += 1
                if not isinstance(result, dict) or (
                    (result.get("worker_id"), result.get("context")) != data.identity
                    or result.get("ambient_revision") != revision
                ):
                    raise UpstreamError("The bridge did not confirm the ambient update.")
                if value:
                    managed[name] = value
                else:
                    managed.pop(name, None)
            refreshed = await self.inventory()
            confirmed = self.snapshot("loaded", refreshed)
            if refreshed.identity != data.identity or refreshed.ambient_revision != revision or (
                confirmed["strengths"] != update.strengths
            ):
                raise UpstreamError("The worker or steering changed during the update. Refresh to reconcile.")
            return confirmed
        except UpstreamError:
            self.shared.uncertain = True
            self.observed = None
            raise
