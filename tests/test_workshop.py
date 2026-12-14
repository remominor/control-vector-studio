import hashlib

import numpy as np
from fastapi.testclient import TestClient
from gguf import GGUFReader, GGUFWriter

from studio.main import Settings, create_app


def make_fixture(path):
    writer = GGUFWriter(path, "controlvector")
    writer.add_string("controlvector.model_hint", "fixture")
    writer.add_tensor("direction.2", np.array([1, 2, 3], dtype=np.float32))
    writer.add_tensor("direction.4", np.array([4, 5, 6], dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def test_workshop_preserves_layout_and_source_and_rejects_bad_exports(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    source = tmp_path / "source.gguf"
    make_fixture(source)
    original = source.read_bytes()
    with TestClient(create_app(Settings()), base_url="http://localhost") as client:
        assert client.get("/workshop").status_code == 200
        import_path = "/api/workshop/import"
        assert client.post(import_path, content=original).status_code == 403
        headers = {"X-Studio-Action": "import-vector"}
        assert client.post(import_path, content=b"not a GGUF", headers=headers).status_code == 422
        imported = client.post(import_path, content=original, headers=headers)
        assert imported.is_success, imported.text
        assert imported.json()["gaps"] == [[3, 3]]
        assert imported.json()["model_hint"] == "fixture"
        source_hash = imported.json()["sha256"]
        path = f"/api/workshop/{source_hash}/mask"
        assert client.post(path, json={"start": 3, "end": 3}).status_code == 422
        masked = client.post(path, json={"start": 2, "end": 2})
        assert masked.is_success, masked.text
        result = masked.json()
        assert result["source_sha256"] == source_hash == hashlib.sha256(original).hexdigest()
        assert result["sha256"] != source_hash
        assert client.post(path, json={"start": 2, "end": 2}).json()["sha256"] == result["sha256"]
        assert client.get(f"/api/workshop/{source_hash}/file").content == original
        output = tmp_path / "masked.gguf"
        output.write_bytes(client.get(result["download"]).content)
    reader = GGUFReader(output)
    assert reader.get_field("studio.mask.source_sha256").contents() == source_hash
    assert [tensor.name for tensor in reader.tensors] == ["direction.2", "direction.4"]
    assert [tuple(tensor.shape) for tensor in reader.tensors] == [(3,), (3,)]
    assert reader.tensors[0].data.tolist() == [1, 2, 3]
    assert reader.tensors[1].data.tolist() == [0, 0, 0]
    assert source.read_bytes() == original
