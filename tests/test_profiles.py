import json

import httpx
import pytest
from fastapi.testclient import TestClient

from studio.main import Settings, create_app


@pytest.fixture
def deployment(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setenv("TEST_BRIDGE_TOKEN", "test-credential")
    path = tmp_path / "profiles.toml"
    path.write_text("""
default_profile = "ik_llama"

[profiles.ik_llama]
backend = "gemma"
model = "gemma"
adopt_legacy_presets = true

[profiles.alias]
backend = "ik_llama"
model = "gemma"

[profiles.basalt]
backend = "basalt"
model = "basalt"

[profiles.sensorybridge]
backend = "sensorybridge"
model = "orthia"
steering_url = "https://ort.example:7777"
steering_token_env = "TEST_BRIDGE_TOKEN"
""")
    legacy = tmp_path / "control-vector-studio" / "presets.json"
    legacy.parent.mkdir()
    legacy.write_text('{"1":{"language":-35}}')

    class Upstream:
        calls = []
        orthia_status = "loaded"
        worker = "worker-1"
        context = "0x10"
        revision = 0
        uploaded = None
        fail_sense = None
        upload_state = None
        ambient = {"Other": 0.65}
        vectors = {}

        def models(self, request):
            self.calls.append((request.method, request.url.path))
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [
                    {"id": "gemma", "status": {"value": "loaded"}},
                    {"id": "basalt", "status": {"value": "unloaded"}},
                    {"id": "orthia", "status": {"value": self.orthia_status}},
                ]})
            if request.url.path == "/v1/chat/completions":
                assert json.loads(request.content)["model"] == "orthia"
                self.orthia_status = "loaded"
                self.context = "0x10"
                return httpx.Response(200, json={"choices": []})
            raise AssertionError(request.url)

        def bridge(self, request):
            self.calls.append((request.method, request.url.path))
            assert request.headers["authorization"] == "Bearer test-credential"
            if request.method == "GET":
                assert request.url.path == "/status"
                return httpx.Response(200, json={
                    "worker_id": self.worker, "context": self.context,
                    "model_id": "orthia",
                    "ambient": self.ambient, "ambient_revision": self.revision,
                    "uploaded_revision": self.uploaded, "last_cvec_rc": 0,
                    "loaded_senses": ["Warmth", "Calm", "Other"],
                    "sense_details": [{"name": name, "il_start": 18, "il_end": 26}
                                      for name in ["Warmth", "Calm", "Other"]],
                    "upload_state": self.upload_state,
                })
            assert request.url.path == "/ambient"
            body = json.loads(request.content)
            assert (body["worker_id"], body["context"], body["expected_revision"]) == (
                self.worker, self.context, self.revision,
            )
            if body["sense"] == self.fail_sense:
                return httpx.Response(503, json={"error": "Busy"})
            if body["strength"]:
                self.ambient[body["sense"]] = body["strength"]
            else:
                self.ambient.pop(body["sense"], None)
            self.revision += 1
            return httpx.Response(200, json={
                "ok": True, "worker_id": self.worker, "context": self.context,
                "ambient_revision": self.revision,
            })

    upstream = Upstream()
    with TestClient(create_app(
        Settings(), httpx.MockTransport(upstream.models), profiles_path=path,
        bridge_transport=httpx.MockTransport(upstream.bridge),
    ), base_url="http://localhost") as client:
        yield client, upstream, legacy


def test_profile_discovery_does_not_connect_and_legacy_presets_are_adopted(deployment):
    client, upstream, legacy = deployment
    config = client.get("/api/profiles").json()
    assert config["default_profile"] == "ik_llama"
    assert [p["backend"] for p in config["profiles"]] == ["ik_llama", "ik_llama", "basalt", "sensorybridge"]
    for profile in config["profiles"]:
        assert client.get(f'/api/profiles/{profile["id"]}/availability').is_success
    assert upstream.calls == [("GET", "/v1/models")] * 4
    assert client.get("/api/profiles/no-such-profile/availability").status_code == 404
    assert client.app.state.studios["ik_llama"].lock is client.app.state.studios["alias"].lock
    expected = {"1": {"language": -35}}
    assert client.get("/api/presets").json() == expected
    assert client.get("/api/profiles/ik_llama/presets").json() == expected
    assert client.get("/api/profiles/alias/presets").json() == {}
    assert json.loads(legacy.read_text()) == expected


def test_orthia_ambient_preserves_external_values_and_reconciles_partial_write(deployment):
    client, upstream, _ = deployment
    path = "/api/profiles/sensorybridge"
    baseline = client.get(path + "/state").json()
    assert baseline["strengths"] == {"Calm": 0, "Other": 65, "Warmth": 0}
    assert next(axis for axis in baseline["axes"] if axis["key"] == "Other")["read_only"]

    def steer(observed, changes):
        return client.put(path + "/steering", json={
            "revision": observed["revision"], "strengths": observed["strengths"] | changes,
        })

    cross = client.put("/api/profiles/basalt/steering", json={
        "revision": baseline["revision"], "strengths": baseline["strengths"],
    })
    assert cross.status_code == 422
    assert steer(baseline, {"Other": 0}).status_code == 409
    upstream.fail_sense = "Warmth"
    assert steer(baseline, {"Calm": 25, "Warmth": 50}).status_code == 502
    assert steer(baseline, {"Warmth": 50}).status_code == 409
    after = client.get(path + "/state").json()
    assert after["strengths"] == {"Calm": 25, "Other": 65, "Warmth": 0}
    assert after["reset_strengths"] == baseline["strengths"]
    assert "Waiting" in after["evidence"]
    upstream.uploaded = upstream.revision
    uploaded = client.get(path + "/state").json()
    assert uploaded["revision"] == after["revision"]
    assert "confirmed the vector upload" in uploaded["evidence"]
    assert client.put(path + "/presets/1", json={"revision": uploaded["revision"]}).json() == {
        "1": {"Calm": 25},
    }
    assert steer(uploaded, after["reset_strengths"]).is_success
    assert upstream.ambient == {"Other": 0.65}


def test_orthia_explicit_connect_and_worker_replacement(deployment):
    client, upstream, _ = deployment
    path = "/api/profiles/sensorybridge"
    upstream.orthia_status = "unloaded"
    upstream.context = None
    assert client.get(path + "/availability").json()["status"] == "unloaded"
    assert upstream.calls == [("GET", "/v1/models")]
    response = client.post(path + "/connect", headers={"X-Studio-Action": "connect"})
    assert response.json()["status"] == "loaded"
    assert ("POST", "/v1/chat/completions") in upstream.calls
    initial = response.json()
    upstream.worker = "worker-2"
    reply = client.put(path + "/steering", json={
        "revision": initial["revision"], "strengths": initial["strengths"] | {"Warmth": 25},
    })
    assert reply.status_code == 409
    assert ("POST", "/ambient") not in upstream.calls


def test_profile_vector_override_uses_the_transferred_engine_path(tmp_path):
    from studio.config import load_profiles
    from studio.main import build_studio

    path = tmp_path / "profiles.toml"
    path.write_text("""
[profiles.workshop]
backend = "ik_llama"
model = "engine"

[profiles.workshop.vector_overrides]
"language.simple" = "/engine/derived/simple-layers-18-26.gguf"
""")
    profiles, default = load_profiles(Settings(), path)
    assert default == "workshop"
    assert profiles[default].settings.vector_overrides["language.simple"].is_absolute()
    assert profiles[default].settings.canonical_backend == "ik_llama"
    adapter = build_studio(profiles[default].settings, None)
    assert adapter.paths["language"]["Simple"] == "/engine/derived/simple-layers-18-26.gguf"
    assert adapter.paths["language"]["Ornate"].endswith("/gemma-4-31B-it-language__ornate.gguf")


def test_bridge_profile_accepts_a_plaintext_lan_url(tmp_path, monkeypatch):
    from studio.config import load_profiles

    monkeypatch.setenv("TEST_BRIDGE_TOKEN", "test-credential")
    path = tmp_path / "profiles.toml"

    def load(url):
        path.write_text(f"""
[profiles.orthia]
backend = "sensorybridge"
model = "orthia-31b-sensory"
steering_url = "{url}"
steering_token_env = "TEST_BRIDGE_TOKEN"
""")
        return load_profiles(Settings(), path)

    profiles, _ = load("https://orthia.example.lan:7777")
    assert profiles["orthia"].steering_url == "https://orthia.example.lan:7777"

    with pytest.warns(UserWarning, match="plaintext http"):
        profiles, _ = load("http://192.168.1.50:7777")
    assert profiles["orthia"].steering_url == "http://192.168.1.50:7777"
    assert profiles["orthia"].steering_ca_file is None

    with pytest.raises(ValueError, match="http:// or https://"):
        load("ssh -V orthia.example.lan")


def test_orthia_adopt_takes_ownership_of_steering_set_elsewhere(deployment):
    client, upstream, _ = deployment
    path = "/api/profiles/sensorybridge"
    state = client.get(path + "/state").json()
    external = next(axis for axis in state["axes"] if axis["key"] == "Other")
    assert external["read_only"] and state["strengths"]["Other"] == 65
    assert state["reset_strengths"]["Other"] == 65, "Reset must not clear what Studio did not set"

    refused = client.put(path + "/steering", json={
        "revision": state["revision"], "strengths": state["strengths"] | {"Other": 0},
    })
    assert refused.status_code == 409

    assert client.post(path + "/adopt", json={"revision": state["revision"]}).status_code == 403
    adopted = client.post(path + "/adopt", json={"revision": state["revision"]},
                          headers={"X-Studio-Action": "adopt"}).json()
    assert not next(axis for axis in adopted["axes"] if axis["key"] == "Other")["read_only"]
    assert adopted["reset_strengths"]["Other"] == 0 and upstream.ambient == {"Other": 0.65}
    assert "outside it" in adopted["message"] and "Reset clears" in adopted["message"]

    cleared = client.put(path + "/steering", json={
        "revision": adopted["revision"], "strengths": adopted["strengths"] | {"Other": 0},
    })
    assert cleared.is_success and upstream.ambient == {}


def test_orthia_separates_a_refused_upload_from_one_still_waiting(deployment):
    client, upstream, _ = deployment
    path = "/api/profiles/sensorybridge"
    baseline = client.get(path + "/state").json()
    upstream.upload_state = "pending"
    upstream.revision += 1
    waiting = client.get(path + "/state").json()["evidence"]
    assert "Waiting" in waiting

    upstream.upload_state = "failed"
    assert "refused" in client.get(path + "/state").json()["evidence"]

    upstream.upload_state = "unchanged"
    assert "already holds" in client.get(path + "/state").json()["evidence"]

    # An older listener reports no state at all; the revision comparison still has to work.
    upstream.upload_state = None
    upstream.uploaded = upstream.revision
    assert "confirmed the vector upload" in client.get(path + "/state").json()["evidence"]
    assert client.put(path + "/steering", json={
        "revision": baseline["revision"], "strengths": baseline["strengths"],
    }).status_code == 409
