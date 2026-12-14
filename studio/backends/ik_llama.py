import math
from dataclasses import asdict
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4

from fastapi import HTTPException
from pydantic import BaseModel

from studio.backends.base import Backend, Update, UpstreamError
from studio.catalog import AXES


class Vector(BaseModel):
    id: int
    path: str
    scale: float
    layer_start: int | None = None
    layer_end: int | None = None
    applied: bool = True
    name: str | None = None
    mode: str | None = None
    fingerprint: str | None = None


class Studio(Backend):
    def __init__(self, settings, client):
        super().__init__(settings, client)
        self.revision = uuid4().hex
        self.observed = None
        self.uncertain = False
        self.configure_axes()

    def configure_axes(self):
        self.axes = []
        self.paths = {}
        for axis in AXES:
            paths = {
                part: str(self.settings.vector_overrides.get(
                    f"{axis.key}.{part.lower()}", axis.path(self.settings.directory, part),
                ))
                for part in ("debias", axis.left, axis.right)
            }
            self.paths[axis.key] = paths
            missing = []
            if self.settings.check_local_vectors:
                missing = [Path(path).name for path in paths.values() if not Path(path).is_file()]
            self.axes.append({**asdict(axis), "missing": missing})

    @property
    def endpoint(self):
        return f"/upstream/{quote(self.settings.model, safe='')}/control-vectors"

    async def inventory(self):
        data = await self.request("GET", self.endpoint)
        try:
            if not isinstance(data, list):
                raise ValueError()
            vectors = [Vector.model_validate(entry) for entry in data]
            if any(not math.isfinite(vector.scale) for vector in vectors):
                raise ValueError()
            if len({vector.id for vector in vectors}) != len(vectors):
                raise ValueError()
            return sorted(vectors, key=lambda vector: vector.id)
        except ValueError as exc:
            raise UpstreamError("The upstream returned an invalid vector inventory.") from exc

    def snapshot(self, status, vectors=(), message=None):
        if status in {"missing", "unloaded"}:
            self.uncertain = False
        fingerprint = (status, tuple(vector.model_dump_json() for vector in vectors), self.uncertain)
        if fingerprint != self.observed:
            self.observed = fingerprint
            self.revision = uuid4().hex
        axes, strengths, conflict = self.vector_state(vectors)
        return {
            "model": self.settings.model,
            "backend": self.settings.backend,
            "axes": axes,
            "status": status,
            "strengths": strengths,
            "revision": self.revision,
            "conflict": conflict,
            "multi_axis": self.settings.multi_axis,
            "uncertain": self.uncertain,
            "message": message,
        }

    def vector_state(self, vectors):
        strengths = dict.fromkeys(self.paths, 0)
        active = {vector.path: vector for vector in vectors if vector.scale != 0}
        conflict = len(active) != sum(vector.scale != 0 for vector in vectors)
        for axis in AXES:
            paths = self.paths[axis.key]
            debias = active.pop(paths["debias"], None)
            left = active.pop(paths[axis.left], None)
            right = active.pop(paths[axis.right], None)
            direction = left or right
            if debias is None and direction is None:
                continue
            if not debias or not direction or (left and right) or not math.isclose(debias.scale, 1.0):
                conflict = True
                continue
            strength = round(direction.scale * 100)
            if (
                not (0 < strength <= 100 and strength % 5 == 0)
                or not math.isclose(direction.scale * 100, strength, abs_tol=0.001)
                or not debias.applied
                or not direction.applied
            ):
                conflict = True
                continue
            strengths[axis.key] = -strength if left else strength
        return self.axes, strengths, conflict or bool(active)

    async def read(self, *, connect=False):
        status = await self.model_status()
        if status != "loaded" and not (connect and status != "missing"):
            return self.snapshot(status)
        vectors = await self.inventory()
        self.uncertain = False
        return self.snapshot("loaded", vectors)

    async def update(self, update: Update):
        if update.strengths.keys() != {axis["key"] for axis in self.axes} or any(
            abs(value) > 100 or value % 5 for value in update.strengths.values()
        ):
            raise HTTPException(422, "Send every axis with a strength from −100 to 100 in steps of five.")
        if sum(value != 0 for value in update.strengths.values()) > 1 and not self.settings.multi_axis:
            raise HTTPException(422, "Simultaneous steering requires verification on this model.")

        status = await self.model_status()
        if status != "loaded":
            self.snapshot(status)
            raise HTTPException(409, "The model is no longer loaded. Connect before editing.")
        vectors = await self.inventory()
        current = self.snapshot(status, vectors)
        if self.uncertain:
            raise HTTPException(409, "Refresh to reconcile the previous update.")
        if current["revision"] != update.revision:
            raise HTTPException(409, "Steering changed elsewhere. Refresh and try again.")
        if current["conflict"]:
            raise HTTPException(409, "Active vectors from outside the studio would be replaced.")

        try:
            await self.apply_strengths(update.strengths, vectors)
            confirmed = self.snapshot("loaded", await self.inventory())
            if confirmed["conflict"] or confirmed["strengths"] != update.strengths:
                raise UpstreamError("The server did not confirm the requested strengths.")
            return confirmed
        except UpstreamError:
            self.uncertain = True
            self.observed = None
            raise

    async def apply_strengths(self, strengths, vectors):
        desired = {}
        for axis, catalog in zip(AXES, self.axes):
            strength = strengths[axis.key]
            if not strength:
                continue
            if catalog["missing"]:
                raise HTTPException(422, f"{axis.label} is missing vector files.")
            paths = self.paths[axis.key]
            desired[paths["debias"]] = 1.0
            desired[paths[axis.left if strength < 0 else axis.right]] = abs(strength) / 100

        existing = {vector.path for vector in vectors}
        missing = desired.keys() - existing
        for path in sorted(missing):
            await self.request("POST", f"{self.endpoint}/load", json={"path": path, "scale": 0.0})
        if missing:
            loaded = await self.inventory()
            if [v for v in loaded if v.scale != 0] != [v for v in vectors if v.scale != 0]:
                raise UpstreamError("Active vectors changed while the studio was loading files.")
            vectors = loaded
        by_path = {vector.path: vector for vector in vectors}
        if not desired.keys() <= by_path.keys():
            raise UpstreamError("The server lost the loaded vectors before applying the update.")
        await self.request("POST", f"{self.endpoint}/apply", json=[
            {"id": by_path[path].id, "scale": scale}
            for path, scale in desired.items()
        ])
