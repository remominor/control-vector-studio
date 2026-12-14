import asyncio
import os
import ssl
import tempfile
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Path as RoutePath, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, StrictInt, TypeAdapter
from starlette.middleware.trustedhost import TrustedHostMiddleware

from studio.backends.base import Update, UpstreamError
from studio.backends.basalt import BasaltStudio
from studio.backends.ik_llama import Studio
from studio.config import Settings, load_profiles
from studio.workshop import workshop_router


class Revision(BaseModel):
    model_config = ConfigDict(extra="forbid")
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


def build_studio(settings, client):
    studio_class = BasaltStudio if settings.backend == "basalt" else Studio
    return studio_class(settings, client)


STATIC = Path(__file__).with_name("static")
PROFILE_PATH = {"parameters": [{
    "name": "profile_id", "in": "path", "required": True, "schema": {"type": "string"},
}]}


def target_locks(profiles):
    groups = []
    for profile_id, profile in profiles.items():
        members, targets = {profile_id}, set(profile.targets)
        separate = []
        for group_members, group_targets in groups:
            if targets & group_targets:
                members.update(group_members)
                targets.update(group_targets)
            else:
                separate.append((group_members, group_targets))
        groups = [*separate, (members, targets)]
    return {profile_id: lock for members, _ in groups for lock in (asyncio.Lock(),) for profile_id in members}


def create_app(settings=None, transport=None, preset_path=None, *, profiles_path=None, bridge_transport=None):
    explicit_settings = settings is not None
    settings = settings or Settings.from_env()
    if profiles_path is None and not explicit_settings:
        profiles_path = os.getenv("STUDIO_PROFILES_FILE") or None
    profiles, default_id = load_profiles(settings, profiles_path)
    state_home = Path(os.getenv("XDG_STATE_HOME") or Path.home() / ".local/state") / "control-vector-studio"
    legacy_names = {"ik_llama": "presets.json", "basalt": "basalt-presets.json"}

    def preset_files(profile_id):
        if preset_path is not None and profile_id == default_id:
            return Path(preset_path), None
        profile = profiles[profile_id]
        legacy = state_home / legacy_names[profile.legacy_backend] if profile.legacy_backend else None
        if profiles_path is None:
            return legacy, None
        return state_home / "profiles" / profile_id / "presets.json", legacy

    def profile_presets(profile_id):
        path, legacy = preset_files(profile_id)
        return read_presets(legacy if legacy is not None and not path.exists() else path)

    def client_args(url, token, adapter_transport, **kwargs):
        return dict(
            base_url=url,
            headers={"Authorization": f"Bearer {token}"} if token else {},
            transport=adapter_transport,
            timeout=httpx.Timeout(630, connect=10),
            **kwargs,
        )

    @asynccontextmanager
    async def lifespan(app):
        locks = target_locks(profiles)
        studios = {}
        bridge_states = {}
        async with AsyncExitStack() as stack:
            for profile_id, profile in profiles.items():
                target = profile.settings
                client = await stack.enter_async_context(httpx.AsyncClient(
                    **client_args(target.url, target.token, transport),
                ))
                if profile.steering_url:
                    from studio.backends.sensorybridge import BridgeState, SensoryBridge

                    trust = ssl.create_default_context(cafile=str(profile.steering_ca_file)) if profile.steering_ca_file else True
                    bridge = await stack.enter_async_context(httpx.AsyncClient(
                        **client_args(profile.steering_url, profile.steering_token, bridge_transport, verify=trust, trust_env=False),
                    ))
                    ownership = bridge_states.setdefault(profile.steering_url, BridgeState())
                    studio = SensoryBridge(target, client, bridge, ownership)
                else:
                    studio = build_studio(target, client)
                studio.lock = locks[profile_id]
                studios[profile_id] = studio
            app.state.studios = studios
            app.state.studio = studios[default_id]
            yield

    app = FastAPI(title="Control Vector Studio", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]", *settings.allowed_hosts])
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    app.include_router(workshop_router(state_home / "workshop"))

    @app.get("/workshop", include_in_schema=False)
    async def workshop():
        return FileResponse(STATIC / "workshop.html")

    @app.get("/", include_in_schema=False)
    async def home():
        return FileResponse(STATIC / "index.html")

    def selected(request):
        profile_id = request.path_params.get("profile_id", default_id)
        if profile_id not in profiles:
            raise HTTPException(404, "Unknown engine profile.")
        return profile_id, request.app.state.studios[profile_id]

    @app.get("/api/profiles")
    async def list_profiles(response: Response):
        response.headers["Cache-Control"] = "no-store"
        return {
            "default_profile": default_id,
            "profiles": [
                {"id": profile.id, "label": profile.label,
                 "model": profile.settings.model, "backend": profile.settings.canonical_backend}
                for profile in profiles.values()
            ],
        }

    @app.get("/api/profiles/{profile_id}/availability", openapi_extra=PROFILE_PATH)
    async def get_availability(request: Request, response: Response):
        profile_id, studio = selected(request)
        response.headers["Cache-Control"] = "no-store"
        try:
            status, message = await studio.model_status(), None
        except UpstreamError as exc:
            status, message = "unreachable", str(exc)
        return {"profile_id": profile_id, "status": status, "message": message,
                "model": studio.settings.model, "backend": studio.settings.canonical_backend}

    async def read(request: Request, response: Response, *, connect=False):
        response.headers["Cache-Control"] = "no-store"
        profile_id, studio = selected(request)
        async with studio.lock:
            try:
                result = await studio.read(connect=connect)
            except UpstreamError as exc:
                result = studio.snapshot("unreachable", message=str(exc))
            return {**result, "profile_id": profile_id}

    @app.get("/api/state")
    @app.get("/api/profiles/{profile_id}/state", openapi_extra=PROFILE_PATH)
    async def get_state(request: Request, response: Response):
        return await read(request, response)

    @app.post("/api/connect")
    @app.post("/api/profiles/{profile_id}/connect", openapi_extra=PROFILE_PATH)
    async def connect(request: Request, response: Response):
        if request.headers.get("x-studio-action") != "connect":
            raise HTTPException(403, "Use the studio to connect.")
        return await read(request, response, connect=True)

    @app.post("/api/adopt")
    @app.post("/api/profiles/{profile_id}/adopt", openapi_extra=PROFILE_PATH)
    async def adopt(revision: Revision, request: Request, response: Response):
        if request.headers.get("x-studio-action") != "adopt":
            raise HTTPException(403, "Use the studio to adopt steering.")
        profile_id, studio = selected(request)
        adopt_profile = getattr(studio, "adopt", None)
        if adopt_profile is None:
            raise HTTPException(422, "Only SensoryBridge profiles have externally managed steering.")
        response.headers["Cache-Control"] = "no-store"
        async with studio.lock:
            try:
                return {**await adopt_profile(revision.revision), "profile_id": profile_id}
            except UpstreamError as exc:
                raise HTTPException(502, str(exc)) from exc

    @app.put("/api/steering")
    @app.put("/api/profiles/{profile_id}/steering", openapi_extra=PROFILE_PATH)
    async def steer(update: Update, request: Request):
        profile_id, studio = selected(request)
        async with studio.lock:
            try:
                return {**await studio.update(update), "profile_id": profile_id}
            except UpstreamError as exc:
                raise HTTPException(502, str(exc)) from exc

    @app.get("/api/presets")
    @app.get("/api/profiles/{profile_id}/presets", openapi_extra=PROFILE_PATH)
    async def list_presets(request: Request, response: Response):
        profile_id, _ = selected(request)
        response.headers["Cache-Control"] = "no-store"
        return profile_presets(profile_id)

    @app.put("/api/presets/{slot}")
    @app.put("/api/profiles/{profile_id}/presets/{slot}", openapi_extra=PROFILE_PATH)
    async def save_preset(request: Request, saved: SavePreset, slot: int = RoutePath(ge=1, le=4)):
        profile_id, studio = selected(request)
        async with studio.lock:
            try:
                current = await studio.read()
            except UpstreamError as exc:
                raise HTTPException(502, str(exc)) from exc
            if current["status"] != "loaded" or current["conflict"] or current["revision"] != saved.revision:
                raise HTTPException(409, "Refresh to confirm the current steering before saving.")
            presets = profile_presets(profile_id)
            presets[str(slot)] = current.get("preset_strengths", current["strengths"])
            write_presets(preset_files(profile_id)[0], presets)
            return presets

    return app


app = create_app()
