import json
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from studio.catalog import AXES, BASALT_VECTORS
from studio.main import Settings, create_app


ENDPOINT = "/upstream/wicked-stuff-vector/control-vectors"


class FakeServer:
    model_status = "loaded"
    fail_load = False
    timeout_apply = False

    def __init__(self):
        self.requests = []
        self.vectors = []

    def handle(self, request):
        body = json.loads(request.content) if request.content else None
        self.requests.append((request.method, request.url.path, body))
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": ([{
                "id": "wicked-stuff-vector", "status": {"value": self.model_status},
            }] if self.model_status != "missing" else [])})
        if request.url.path == ENDPOINT:
            self.model_status = "loaded"
            return httpx.Response(200, json=self.vectors)
        if request.url.path == ENDPOINT + "/load":
            if self.fail_load:
                return httpx.Response(400, json={"error": "Vector dimension mismatch"})
            vector_id = 5 + 2 * len(self.vectors)
            self.vectors.append({**body, "id": vector_id, "applied": False})
            return httpx.Response(200, json={"success": True, "id": vector_id})
        if request.url.path == ENDPOINT + "/apply":
            scale_by_id = {entry["id"]: entry["scale"] for entry in body}
            for vector in self.vectors:
                vector["scale"] = scale_by_id.get(vector["id"], 0)
                vector["applied"] = bool(vector["scale"])
            if self.timeout_apply:
                raise httpx.ReadTimeout("Apply response lost", request=request)
            return httpx.Response(200, json={"success": True})
        raise AssertionError(f"Unexpected upstream route {request.url.path}")


@pytest.fixture
def rig(tmp_path):
    for axis in AXES:
        for part in ("debias", axis.left, axis.right):
            Path(axis.path(tmp_path, part)).touch()
    settings = replace(Settings(), directory=tmp_path)
    upstream = FakeServer()
    with TestClient(
        create_app(settings, httpx.MockTransport(upstream.handle)),
        base_url="http://localhost",
    ) as client:
        yield client, upstream


def state(client):
    return client.get("/api/state").json()


def update(client, observed, **changes):
    return client.put("/api/steering", json={
        "revision": observed["revision"],
        "strengths": dict.fromkeys(observed["strengths"], 0) | changes,
    })


def test_cold_status_does_not_start_model(rig):
    client, upstream = rig
    upstream.model_status = "unloaded"
    observed = state(client)
    assert observed["status"] == "unloaded"
    assert len(observed["axes"]) == 9
    assert all(not axis["missing"] for axis in observed["axes"])
    assert [path for _, path, _ in upstream.requests] == ["/v1/models"]
    assert client.post("/api/connect").status_code == 403
    assert client.post("/api/connect", headers={"X-Studio-Action": "connect"}).json()["status"] == "loaded"


def test_missing_model_skips_passthrough(rig):
    client, upstream = rig
    upstream.model_status = "missing"
    assert client.post("/api/connect", headers={"X-Studio-Action": "connect"}).json()["status"] == "missing"
    assert [path for _, path, _ in upstream.requests] == ["/v1/models"]


def test_direction_switch_stale_tab_and_reset(rig):
    client, upstream = rig
    baseline = state(client)
    assert state(client)["revision"] == baseline["revision"]
    result = update(client, baseline, language=-35)
    assert result.status_code == 200
    simple = result.json()
    assert simple["strengths"]["language"] == -35
    assert {Path(v["path"]).stem.split("__")[1]: v["scale"] for v in upstream.vectors} == {
        "debias": 1.0, "simple": 0.35,
    }
    assert update(client, baseline, language=50).status_code == 409
    ornate = update(client, simple, language=70).json()
    assert ornate["strengths"]["language"] == 70
    assert upstream.requests[-2][2] == [{"id": 5, "scale": 1.0}, {"id": 9, "scale": 0.7}]
    assert update(client, ornate).status_code == 200
    assert upstream.requests[-2] == ("POST", ENDPOINT + "/apply", [])
    assert all(v["scale"] == 0 for v in upstream.vectors)


def test_combined_requires_verification_and_valid_input(rig):
    client, upstream = rig
    baseline = state(client)
    assert update(client, baseline, language=50, storytelling=50).status_code == 422
    assert update(client, baseline, language=33).status_code == 422
    assert update(client, baseline, unknown=0).status_code == 422
    assert update(client, baseline, language=True).status_code == 422
    assert all(method == "GET" for method, _, _ in upstream.requests)


def test_verified_combination_applies_both_pairs(rig):
    client, upstream = rig
    settings = replace(client.app.state.studio.settings, multi_axis=True)
    with TestClient(create_app(settings, httpx.MockTransport(upstream.handle)), base_url="http://localhost") as verified:
        response = update(verified, state(verified), language=-30, storytelling=80)
        assert response.status_code == 200
        assert sum(v["scale"] == 1 for v in upstream.vectors) == 2
        assert sorted(v["scale"] for v in upstream.vectors) == [0.3, 0.8, 1, 1]


def test_load_failure_avoids_apply(rig):
    client, upstream = rig
    upstream.fail_load = True
    result = update(client, state(client), language=40)
    assert result.status_code == 502
    assert "dimension mismatch" in result.json()["detail"]
    assert not any(path.endswith("/apply") for _, path, _ in upstream.requests)
    assert state(client)["strengths"]["language"] == 0


def test_reconciles_ambiguous_apply_before_retry(rig):
    client, upstream = rig
    baseline = state(client)
    upstream.timeout_apply = True
    assert update(client, baseline, language=40).status_code == 502
    assert update(client, baseline, language=50).status_code == 409
    assert state(client)["strengths"]["language"] == 40


def test_restart_and_external_conflict(rig):
    client, upstream = rig
    before = update(client, state(client), language=40).json()
    upstream.vectors.clear()
    upstream.model_status = "unloaded"
    assert update(client, before, language=30).status_code == 409
    assert state(client)["strengths"]["language"] == 0
    upstream.model_status = "loaded"
    upstream.vectors.append({"id": 10, "path": "/other.gguf", "scale": 1})
    after = state(client)
    assert after["conflict"]
    assert update(client, after).status_code == 409


def test_static_and_loopback_host(rig):
    client, _ = rig
    assert "Model steering" in client.get("/").text
    assert client.get("/static/studio.js").status_code == 200
    assert client.get("/", headers={"Host": "elsewhere.test"}).status_code == 400


def test_presets_survive_app_restart_and_require_confirmed_state(rig, tmp_path):
    client, upstream = rig
    settings = client.app.state.studio.settings
    path = tmp_path / "state" / "presets.json"
    transport = httpx.MockTransport(upstream.handle)
    with TestClient(create_app(settings, transport, path), base_url="http://localhost") as first:
        baseline = state(first)
        tuned = update(first, baseline, initiative_vs_passivity=-35).json()
        assert first.put("/api/presets/1", json={"revision": baseline["revision"]}).status_code == 409
        saved = first.put("/api/presets/1", json={"revision": tuned["revision"]})
        assert saved.json() == {"1": tuned["strengths"]}
        assert first.put("/api/presets/5", json={"revision": tuned["revision"]}).status_code == 422
        assert update(first, tuned).status_code == 200
    with TestClient(create_app(settings, transport, path), base_url="http://localhost") as restarted:
        preset = restarted.get("/api/presets").json()["1"]
        assert preset["initiative_vs_passivity"] == -35
        reply = update(restarted, state(restarted), **preset)
        assert reply.json()["strengths"] == preset


BASALT_MODEL = "basalt-qwen4-35b-vector"
BASALT_ENDPOINT = f"/upstream/{BASALT_MODEL}/control-vectors"


class FakeBasalt:
    def __init__(self):
        self.vectors = [
            {"id": 7, "name": "simple", "path": "/remote/simple.gguf", "mode": "add", "scale": 0},
            {"id": 12, "name": "ornate", "path": "/remote/ornate.gguf", "mode": "add", "scale": 0},
            {"id": 23, "name": "debias", "path": "/remote/debias.gguf", "mode": "project", "scale": 0},
        ]
        self.applies = []
        self.loads = []
        self.unloads = []
        self.next_id = 100
        self.capacity = 32

    def handle(self, request):
        assert request.headers["Authorization"] == "Bearer test-token"
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": BASALT_MODEL, "status": {"value": "loaded"}}]})
        if request.url.path == BASALT_ENDPOINT:
            return httpx.Response(200, json=self.vectors)
        changes = json.loads(request.content)
        if request.url.path == BASALT_ENDPOINT + "/load":
            assert len(self.vectors) < self.capacity
            self.loads.append(changes)
            self.next_id += 1
            vector = {**changes, "id": self.next_id, "applied": False}
            self.vectors.append(vector)
            return httpx.Response(200, json={"success": True, **vector})
        if request.url.path == BASALT_ENDPOINT + "/unload":
            vector_id = changes["id"]
            self.unloads.append(vector_id)
            self.vectors = [vector for vector in self.vectors if vector["id"] != vector_id]
            return httpx.Response(200, json={"success": True, "id": vector_id})
        assert request.url.path == BASALT_ENDPOINT + "/apply"
        self.applies.append(changes)
        by_id = {entry["id"]: entry["scale"] for entry in changes}
        for vector in self.vectors:
            if not by_id or vector["id"] in by_id:
                vector["scale"] = by_id.get(vector["id"], 0)
                vector["applied"] = bool(vector["scale"])
        return httpx.Response(200, json={"success": True})


@pytest.fixture
def basalt_rig(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setenv("STUDIO_BACKEND", "basalt")
    monkeypatch.setenv("STUDIO_MODEL", BASALT_MODEL)
    monkeypatch.setenv("STUDIO_MULTI_AXIS", "1")
    monkeypatch.setenv("STUDIO_UPSTREAM_TOKEN", "test-token")
    monkeypatch.setenv("STUDIO_ALLOWED_HOSTS", "unraid.lan")
    monkeypatch.setenv("STUDIO_BASALT_VECTOR_DIR", "/collection")
    upstream = FakeBasalt()
    with TestClient(
        create_app(transport=httpx.MockTransport(upstream.handle)),
        base_url="http://unraid.lan:8765",
    ) as client:
        yield client, upstream


def test_basalt_direction_switch_clears_previous_vector_and_restores_preset(basalt_rig, tmp_path):
    client, upstream = basalt_rig
    assert client.get("/").status_code == 200
    assert client.get("/", headers={"Host": "other.lan"}).status_code == 400
    observed = state(client)
    assert len(observed["strengths"]) == 24
    assert set(observed["strengths"].values()) == {0}
    assert all(not axis["missing"] for axis in observed["axes"])

    simple = update(client, observed, language=-35, debias=-25).json()
    assert simple["strengths"] == observed["strengths"] | {"language": -35, "debias": -25}
    assert client.put("/api/presets/1", json={"revision": simple["revision"]}).status_code == 200
    ornate = update(client, simple, language=40).json()
    assert ornate["strengths"] == observed["strengths"] | {"language": 40}
    assert upstream.applies[-1] == [{"id": 7, "scale": 0}, {"id": 12, "scale": 0.4}, {"id": 23, "scale": 0}]

    preset = client.get("/api/presets").json()["1"]
    assert update(client, ornate, **preset).json()["strengths"] == simple["strengths"]
    assert update(client, state(client)).json()["strengths"] == observed["strengths"]
    assert (tmp_path / "control-vector-studio" / "basalt-presets.json").is_file()
    assert not (tmp_path / "control-vector-studio" / "presets.json").exists()


def test_basalt_reports_missing_projection_and_protects_external_steering(basalt_rig):
    client, upstream = basalt_rig
    upstream.vectors[2]["mode"] = "add"
    observed = state(client)
    assert observed["axes"][1]["missing"] == ["language__debias"]
    assert update(client, observed, debias=25).status_code == 422

    upstream.vectors.append({"id": 42, "name": "external", "path": "/remote/external.gguf", "scale": 0.5})
    observed = state(client)
    assert observed["conflict"]
    assert update(client, observed, language=25).status_code == 409
    assert not upstream.applies


def test_basalt_loads_poles_projections_and_mean_differences_from_remote_path(basalt_rig):
    client, upstream = basalt_rig
    requested = {
        "character_focus": 45,
        "character_focus_debias": 25,
        "character_focus_mean_difference": -25,
    }
    initial = state(client)
    reply = update(client, initial, **requested)
    assert reply.status_code == 200, reply.text
    assert reply.json()["strengths"] == initial["strengths"] | requested
    assert upstream.loads == [
        {"path": f"/collection/character_focus__{part}.gguf",
         "name": f"studio.character_focus__{part}", "mode": mode, "scale": 0, "layer_start": 2, "layer_end": 38}
        for part, mode in [("debias", "project"), ("dialogue", "add"), ("mean-difference", "add")]
    ]
    assert len(BASALT_VECTORS) == 32


def test_basalt_rejects_over_capacity_and_reclaims_only_studio_registrations(basalt_rig):
    client, upstream = basalt_rig
    upstream.capacity = 8
    studio = client.app.state.studio
    studio.settings = replace(studio.settings, basalt_registry_capacity=8)
    first_mix = {
        "character_focus": 25, "character_focus_debias": 25,
        "empathy_vs_sociopathy": -25, "honesty_vs_machiavellianism": 25,
        "storytelling": 25,
    }
    initial = state(client)
    assert update(client, initial, **first_mix, storytelling_debias=25).status_code == 422
    assert not upstream.loads and not upstream.unloads and not upstream.applies
    full = update(client, initial, **first_mix)
    assert full.status_code == 200, full.text
    assert len(upstream.vectors) == 8
    runtime_ids = {vector["id"] for vector in upstream.vectors if vector["name"].startswith("studio.")}
    switched = update(client, full.json(), **(first_mix | {"storytelling": -25}))
    assert switched.status_code == 200, switched.text
    assert len(upstream.unloads) == 1
    assert upstream.unloads[0] in runtime_ids
    assert switched.json()["strengths"]["storytelling"] == -25

    off = update(client, switched.json())
    external_id = next(vector["id"] for vector in upstream.vectors if vector["id"] not in {7, 12, 23})
    foreign = next(vector for vector in upstream.vectors if vector["id"] == external_id)
    foreign["name"] = "other-client"
    result = update(client, state(client), **first_mix, storytelling_mean_difference=15)
    assert off.status_code == 200 and result.status_code == 422
    assert external_id not in upstream.unloads


def test_remote_gemma_does_not_need_vector_files_in_studio(tmp_path, monkeypatch):
    directory = tmp_path / "engine-only"
    monkeypatch.setenv("STUDIO_BACKEND", "gemma")
    monkeypatch.setenv("STUDIO_MODEL", "")
    monkeypatch.setenv("STUDIO_VECTOR_DIR", str(directory))
    monkeypatch.setenv("STUDIO_CHECK_LOCAL_VECTORS", "0")
    upstream = FakeServer()
    with TestClient(
        create_app(transport=httpx.MockTransport(upstream.handle), preset_path=tmp_path / "presets.json"),
        base_url="http://localhost",
    ) as client:
        observed = state(client)
        assert observed["model"] == "wicked-stuff-vector"
        assert all(not axis["missing"] for axis in observed["axes"])
        assert not directory.exists()

        result = update(client, observed, language=-35)
        assert result.status_code == 200, result.text
        loaded_paths = {body["path"] for method, path, body in upstream.requests if path == ENDPOINT + "/load"}
        assert loaded_paths == {
            str(directory / "gemma-4-31B-it-language__simple.gguf"),
            str(directory / "gemma-4-31B-it-language__debias.gguf"),
        }
        assert result.json()["strengths"]["language"] == -35


@pytest.mark.parametrize("preload", [False, True])
def test_basalt_supports_large_mixes_and_full_stage7_registry(basalt_rig, preload):
    client, upstream = basalt_rig
    if preload:
        # The Stage 7 manifest keeps the three original language aliases.
        for name, mode in BASALT_VECTORS.items():
            if name in {"language__simple", "language__ornate", "language__debias"}:
                continue
            upstream.vectors.append({
                "id": 30 + len(upstream.vectors), "name": name, "path": f"/collection/{name}.gguf",
                "mode": mode, "scale": 0,
            })

    initial = state(client)
    mix = dict.fromkeys(initial["strengths"], 25)
    forward = update(client, initial, **mix)
    assert forward.status_code == 200, forward.text
    assert forward.json()["strengths"] == mix
    assert len(upstream.applies[-1]) == 24
    assert len(upstream.loads) == (0 if preload else 22)

    other_direction = dict.fromkeys(mix, -25)
    reverse = update(client, forward.json(), **other_direction)
    assert reverse.status_code == 200, reverse.text
    assert reverse.json()["strengths"] == other_direction
    assert len(upstream.vectors) == 32
    assert not upstream.unloads
