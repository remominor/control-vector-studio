import asyncio
import math
import os
import tempfile
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4

import httpx
from fastapi import FastAPI, HTTPException, Path as RoutePath, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, StrictInt, TypeAdapter
from starlette.middleware.trustedhost import TrustedHostMiddleware

from studio.catalog import AXES, BASALT_AXES, BASALT_CONTROLS, BASALT_VECTORS


@dataclass(frozen=True)
class Settings:
    url: str = "http://127.0.0.1:8080"
    model: str = "wicked-stuff-vector"
    directory: Path = Path("/mnt/storage/models/gemma4/vectors")
    multi_axis: bool = False
    token: str = ""
    backend: str = "gemma"
    allowed_hosts: tuple[str, ...] = ()
    basalt_directory: Path = Path("/mnt/storage/models/qwen4-35b-a3b/vectors")
    check_local_vectors: bool = True
    basalt_registry_capacity: int = 32

    @classmethod
    def from_env(cls):
        defaults = cls()
        url = os.getenv("STUDIO_UPSTREAM_URL", defaults.url).rstrip("/")
        backend = os.getenv("STUDIO_BACKEND", defaults.backend)
        if backend not in {"gemma", "basalt"}:
            raise ValueError("STUDIO_BACKEND must be gemma or basalt.")
        default_model = "basalt-qwen4-35b-vector" if backend == "basalt" else defaults.model
        model = os.getenv("STUDIO_MODEL") or default_model
        directory = Path(os.getenv("STUDIO_VECTOR_DIR", str(defaults.directory)))
        check_local_vectors = os.getenv("STUDIO_CHECK_LOCAL_VECTORS", "1") == "1"
        if backend == "gemma" and not check_local_vectors and not directory.is_absolute():
            raise ValueError("STUDIO_VECTOR_DIR must be an absolute path on the ik_llama.cpp host.")
        return cls(
            url=url,
            model=model,
            directory=directory.absolute(),
            multi_axis=(os.getenv("STUDIO_MULTI_AXIS") or ("1" if backend == "basalt" else "0")) == "1",
            check_local_vectors=check_local_vectors,
            basalt_registry_capacity=int(os.getenv("STUDIO_BASALT_REGISTRY_CAPACITY", str(defaults.basalt_registry_capacity))),
            token=os.getenv("STUDIO_UPSTREAM_TOKEN", ""),
            backend=backend,
            basalt_directory=Path(os.getenv("STUDIO_BASALT_VECTOR_DIR", str(defaults.basalt_directory))),
            allowed_hosts=tuple(
                host.strip() for host in os.getenv("STUDIO_ALLOWED_HOSTS", "").split(",") if host.strip()
            ),
        )


class Update(BaseModel):
    model_config = ConfigDict(extra="forbid")
    strengths: dict[str, StrictInt]
    revision: str


class SavePreset(BaseModel):
    revision: str


PRESETS = TypeAdapter(dict[str, dict[str, StrictInt]])


def read_presets(path):
    try:
        return PRESETS.validate_json(path.read_bytes())
    except FileNotFoundError:
        return {}
    except (ValueError, OSError) as exc:
        raise HTTPException(500, "Could not read the preset file.") from exc


def write_presets(path, presets):
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(PRESETS.dump_json(presets, indent=2))
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    except OSError as exc:
        raise HTTPException(500, "Could not save the preset file.") from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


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


class UpstreamError(Exception):
    pass


class Studio:
    def __init__(self, settings: Settings, client: httpx.AsyncClient):
        self.settings = settings
        self.client = client
        self.lock = asyncio.Lock()
        self.revision = uuid4().hex
        self.observed = None
        self.uncertain = False
        self.configure_axes()

    def configure_axes(self):
        self.axes = []
        self.paths = {}
        for axis in AXES:
            paths = {part: axis.path(self.settings.directory, part) for part in ("debias", axis.left, axis.right)}
            self.paths[axis.key] = paths
            missing = []
            if self.settings.check_local_vectors:
                missing = [Path(path).name for path in paths.values() if not Path(path).is_file()]
            self.axes.append({**asdict(axis), "missing": missing})

    async def request(self, method, path, **kwargs):
        try:
            response = await self.client.request(method, path, **kwargs)
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPStatusError as exc:
            try:
                body = exc.response.json()
                detail = body.get("error") or body.get("message") if isinstance(body, dict) else None
                if isinstance(detail, dict):
                    detail = detail.get("message")
            except ValueError:
                detail = None
            suffix = f" — {str(detail)[:300]}" if detail else ""
            raise UpstreamError(f"llama-swap returned HTTP {exc.response.status_code}{suffix}") from exc
        except httpx.TimeoutException as exc:
            raise UpstreamError("llama-swap timed out. Refresh to check the model state.") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise UpstreamError("Could not read a response from llama-swap.") from exc
        if isinstance(data, dict) and data.get("success") is False:
            raise UpstreamError(str(data.get("error") or "The server rejected the change.")[:300])
        return data

    @property
    def endpoint(self):
        return f"/upstream/{quote(self.settings.model, safe='')}/control-vectors"

    async def model_status(self):
        data = await self.request("GET", "/v1/models", timeout=10)
        try:
            for model in data["data"]:
                if model["id"] == self.settings.model:
                    status = model.get("status", {}).get("value")
                    return status if status in {"loaded", "unloaded", "loading"} else "available"
        except (TypeError, KeyError, AttributeError) as exc:
            raise UpstreamError("llama-swap returned an invalid model list.") from exc
        return "missing"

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


class BasaltStudio(Studio):
    managed_prefix = "studio."
    legacy_names = {name: f"language__{name}" for name in ("simple", "ornate", "debias")}

    def configure_axes(self):
        if self.settings.basalt_registry_capacity < 1:
            raise ValueError("STUDIO_BASALT_REGISTRY_CAPACITY must be positive.")
        if not self.settings.basalt_directory.is_absolute():
            raise ValueError("STUDIO_BASALT_VECTOR_DIR must be an absolute path on the Basalt host.")
        self.axes = [
            {**asdict(axis), "group": BASALT_AXES[index - index % 3].key, "advanced": index % 3 != 0}
            for index, axis in enumerate(BASALT_AXES)
        ]
        self.paths = {
            name: str(self.settings.basalt_directory / f"{name}.gguf") for name in BASALT_VECTORS
        }
        self.names_by_path = {path: name for name, path in self.paths.items()}

    def registered_vectors(self, vectors):
        registered = {}
        collisions = set()
        for vector in vectors:
            name = self.names_by_path.get(vector.path)
            legacy = self.legacy_names.get(vector.name)
            if legacy and Path(vector.path).name in {f"{vector.name}.gguf", f"{legacy}.gguf"}:
                name = legacy
            if name is None:
                continue
            if name in registered or BASALT_VECTORS[name] != vector.mode:
                collisions.add(name)
            else:
                registered[name] = vector
        return registered, collisions

    def vector_state(self, vectors):
        registered, collisions = self.registered_vectors(vectors)
        conflict = False
        scales = dict.fromkeys(BASALT_VECTORS, 0)
        for name, vector in registered.items():
            if not vector.scale:
                continue
            magnitude = vector.scale * 100
            strength = round(magnitude) if abs(magnitude) <= 100.001 else 0
            if (
                not strength or strength % 5 or not math.isclose(magnitude, strength, abs_tol=0.001)
                or not vector.applied
            ):
                conflict = True
                continue
            scales[name] = strength
        known_ids = {vector.id for name, vector in registered.items() if name not in collisions}
        conflict |= any(vector.scale != 0 and vector.id not in known_ids for vector in vectors)

        axes = []
        strengths = {}
        for control, axis in zip(BASALT_CONTROLS, self.axes):
            positive = scales[control.positive]
            negative = scales.get(control.negative, 0)
            if control.negative and (positive < 0 or negative < 0 or bool(positive and negative)):
                conflict = True
            strengths[control.axis.key] = positive - negative
            axes.append({**axis, "missing": sorted(collisions.intersection(control.scales(0)))})
        return axes, strengths, conflict

    async def apply_strengths(self, strengths, vectors):
        desired = {
            name: scale / 100
            for control in BASALT_CONTROLS
            for name, scale in control.scales(strengths[control.axis.key]).items()
        }
        registered, collisions = self.registered_vectors(vectors)
        active = {name for name, scale in desired.items() if scale}
        if blocked := active & collisions:
            raise HTTPException(422, f"Conflicting registry entries for {', '.join(sorted(blocked))}.")
        missing = sorted(active - registered.keys())
        reclaimable = sorted(
            (vector for name, vector in registered.items()
             if name not in active and name not in collisions and vector.name == self.managed_prefix + name),
            key=lambda vector: (vector.scale != 0, vector.id),
        )
        capacity = self.settings.basalt_registry_capacity
        free = max(0, capacity - len(vectors))
        to_reclaim = max(0, len(missing) - free)
        if to_reclaim > len(reclaimable):
            raise HTTPException(
                422, f"Basalt has {capacity} registry slots. Use fewer vectors or free unused slots upstream."
            )

        expected = {vector.id: vector for vector in vectors}
        for vector in reclaimable[:to_reclaim]:
            await self.request("POST", f"{self.endpoint}/unload", json={"id": vector.id})
            del expected[vector.id]
        for name in missing:
            await self.request("POST", f"{self.endpoint}/load", json={
                "path": self.paths[name], "name": self.managed_prefix + name,
                "mode": BASALT_VECTORS[name], "scale": 0, "layer_start": 2, "layer_end": 38,
            })
        if missing:
            refreshed = await self.inventory()
            registered, collisions = self.registered_vectors(refreshed)
            loaded = {registered[name].id for name in missing if name in registered}
            if (
                not active <= registered.keys() or active & collisions or len(loaded) != len(missing)
                or {vector.id: vector for vector in refreshed if vector.id not in loaded} != expected
                or any(vector.scale for vector in refreshed if vector.id in loaded)
            ):
                raise UpstreamError("The vector registry changed while preparing the update. Refresh before retrying.")

        changes = [
            {"id": vector.id, "scale": desired[name]}
            for name, vector in registered.items()
            if name not in collisions and not math.isclose(vector.scale, desired[name], abs_tol=0.00001)
        ]
        if changes:
            await self.request("POST", f"{self.endpoint}/apply", json=changes)


def build_studio(settings, client):
    studio_class = BasaltStudio if settings.backend == "basalt" else Studio
    return studio_class(settings, client)


STATIC = Path(__file__).with_name("static")


def create_app(settings=None, transport=None, preset_path=None):
    settings = settings or Settings.from_env()
    if preset_path is None:
        state_home = Path(os.getenv("XDG_STATE_HOME") or Path.home() / ".local/state")
        filename = "basalt-presets.json" if settings.backend == "basalt" else "presets.json"
        preset_path = state_home / "control-vector-studio" / filename

    @asynccontextmanager
    async def lifespan(app):
        headers = {"Authorization": f"Bearer {settings.token}"} if settings.token else {}
        async with httpx.AsyncClient(
            base_url=settings.url, headers=headers, transport=transport,
            timeout=httpx.Timeout(630, connect=10),
        ) as client:
            app.state.studio = build_studio(settings, client)
            yield

    app = FastAPI(title="Control Vector Studio", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]", *settings.allowed_hosts])
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    async def home():
        return FileResponse(STATIC / "index.html")

    async def read(request: Request, response: Response, *, connect=False):
        response.headers["Cache-Control"] = "no-store"
        studio = request.app.state.studio
        async with studio.lock:
            try:
                return await studio.read(connect=connect)
            except UpstreamError as exc:
                return studio.snapshot("unreachable", message=str(exc))

    @app.get("/api/state")
    async def get_state(request: Request, response: Response):
        return await read(request, response)

    @app.post("/api/connect")
    async def connect(request: Request, response: Response):
        if request.headers.get("x-studio-action") != "connect":
            raise HTTPException(403, "Use the studio to connect.")
        return await read(request, response, connect=True)

    @app.put("/api/steering")
    async def steer(update: Update, request: Request):
        studio = request.app.state.studio
        async with studio.lock:
            try:
                return await studio.update(update)
            except UpstreamError as exc:
                raise HTTPException(502, str(exc)) from exc

    @app.get("/api/presets")
    async def list_presets(response: Response):
        response.headers["Cache-Control"] = "no-store"
        return read_presets(preset_path)

    @app.put("/api/presets/{slot}")
    async def save_preset(request: Request, saved: SavePreset, slot: int = RoutePath(ge=1, le=4)):
        studio = request.app.state.studio
        async with studio.lock:
            try:
                current = await studio.read()
            except UpstreamError as exc:
                raise HTTPException(502, str(exc)) from exc
            if current["status"] != "loaded" or current["conflict"] or current["revision"] != saved.revision:
                raise HTTPException(409, "Refresh to confirm the current steering before saving.")
            presets = read_presets(preset_path)
            presets[str(slot)] = current["strengths"]
            write_presets(preset_path, presets)
            return presets

    return app


app = create_app()
