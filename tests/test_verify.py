import json
import sys

import numpy as np
import pytest
from gguf import GGUFWriter

from studio.catalog import AXES
from studio.config import Settings, load_profiles
from studio.layouts import (
    check_manifest,
    emit_manifest,
    inspect_layout,
    resolve_vector_paths,
)
from studio.main import build_studio
from studio.verify import check_files, main

VECTORS = {"width": 3, "layers": (2, 4)}


def make_vector(path, *, width=3, layers=(2, 4), dtype=np.float32):
    writer = GGUFWriter(str(path), "controlvector")
    writer.add_string("controlvector.model_hint", "fixture")
    for layer in layers:
        writer.add_tensor(f"direction.{layer}", np.zeros(width, dtype=dtype))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def make_set(directory, **facts):
    """Write every catalog vector so a profile resolves a complete set."""
    for axis in AXES:
        for part in ("debias", axis.left, axis.right):
            make_vector(axis.path(directory, part), **facts)


def derived(tmp_path, **facts):
    """Write one derived vector outside the catalog directory, as the Workshop exports."""
    path = tmp_path / "derived" / "language__simple-layers-2-4.gguf"
    path.parent.mkdir(exist_ok=True)
    return make_vector(path, **facts)


def profile_file(tmp_path, directory, *, override=None, default="engine"):
    """Write a profiles.toml deployment and return its profiles and the file path."""
    path = tmp_path / "profiles.toml"
    overrides = f"""
[profiles.{default}.vector_overrides]
"language.simple" = "{override}"
""" if override else ""
    path.write_text(f"""
default_profile = "{default}"

[profiles.{default}]
backend = "ik_llama"
model = "engine-model"
vector_directory = "{directory}"
check_local_vectors = true
{overrides}""")
    profiles, _ = load_profiles(Settings(), path)
    return profiles, path


def test_inspect_layout_reports_the_dense_layout(tmp_path):
    path = make_vector(tmp_path / "v.gguf", width=5, layers=(2, 7, 9))
    layout = inspect_layout(path)
    assert (layout.width, layout.layers, layout.tensors, layout.f32) == (5, 9, 3, True)
    assert layout.dtype == "F32"
    assert layout.as_json() == {"width": 5, "layers": 9, "dtype": "F32", "tensors": 3, "f32": True}


def test_inspect_layout_rejects_a_file_it_cannot_read(tmp_path):
    path = tmp_path / "broken.gguf"
    path.write_bytes(b"not a control vector")
    with pytest.raises(ValueError, match="Could not read the vector file"):
        inspect_layout(path)


def test_check_files_names_the_vector_with_a_different_highest_layer(tmp_path, capsys):
    make_set(tmp_path, **VECTORS)
    offender = derived(tmp_path, layers=(2, 6))
    profiles, _ = profile_file(tmp_path, tmp_path, override=offender)
    with pytest.raises(ValueError) as failure:
        check_files(profiles["engine"].settings)
    assert "unequal dense layouts" in str(failure.value)
    assert str(offender) in str(failure.value)
    assert "language__simple-layers-2-4.gguf is 3 × 6" in str(failure.value)
    assert capsys.readouterr().out == ""


def test_check_files_accepts_a_compatible_vector_override(tmp_path, capsys):
    make_set(tmp_path, **VECTORS)
    override = derived(tmp_path, layers=(2, 4))
    profiles, _ = profile_file(tmp_path, tmp_path, override=override)
    assert check_files(profiles["engine"].settings) == (3, 4)
    assert "All 27 vectors have a compatible dense layout of 3 × 4." in capsys.readouterr().out


@pytest.mark.parametrize("facts", [{"width": 8}, {"dtype": np.float16}], ids=["width", "dtype"])
def test_check_files_rejects_an_incompatible_vector_override(tmp_path, facts):
    make_set(tmp_path, **VECTORS)
    override = derived(tmp_path, **facts)
    profiles, _ = profile_file(tmp_path, tmp_path, override=override)
    with pytest.raises(ValueError) as failure:
        check_files(profiles["engine"].settings)
    assert str(override) in str(failure.value)


def test_resolved_paths_are_the_paths_the_engine_loads(tmp_path):
    make_set(tmp_path, **VECTORS)
    override = derived(tmp_path)
    profiles, _ = profile_file(tmp_path, tmp_path, override=override)
    settings = profiles["engine"].settings
    assert resolve_vector_paths(settings) == build_studio(settings, None).paths
    assert resolve_vector_paths(settings)["language"]["Simple"] == str(override)


def test_manifest_round_trip_verifies_a_profile_emitted_on_the_engine(tmp_path, capsys):
    make_set(tmp_path, **VECTORS)
    override = derived(tmp_path)
    profiles, _ = profile_file(tmp_path, tmp_path, override=override)
    settings = profiles["engine"].settings
    destination = tmp_path / "manifest.json"
    assert emit_manifest(destination, settings, profile_id="engine")["model"] == "engine-model"
    document = json.loads(destination.read_text())
    assert len(document["vectors"]) == 27
    assert {key for key in document["vectors"][0]} == {
        "path", "bytes", "width", "layers", "dtype", "tensors", "f32", "error",
    }
    assert all(entry["error"] is None and entry["bytes"] > 0 for entry in document["vectors"])
    assert check_manifest(destination, settings, profile_id="engine") == (3, 4)
    assert "Manifest verified: profile engine resolves 27 vectors" in capsys.readouterr().out


def test_manifest_lists_unreadable_vectors_and_check_names_them(tmp_path):
    make_set(tmp_path, **VECTORS)
    missing = tmp_path / "derived" / "absent.gguf"
    profiles, _ = profile_file(tmp_path, tmp_path, override=missing)
    settings = profiles["engine"].settings
    destination = tmp_path / "manifest.json"
    emit_manifest(destination, settings, profile_id="engine")
    entry = next(e for e in json.loads(destination.read_text())["vectors"]
                 if e["path"] == str(missing))
    assert entry["error"] and entry["width"] is None and entry["bytes"] is None
    with pytest.raises(ValueError, match="not readable on the engine host") as failure:
        check_manifest(destination, settings, profile_id="engine")
    assert str(missing) in str(failure.value)


def test_check_manifest_rejects_a_tampered_width(tmp_path):
    make_set(tmp_path, **VECTORS)
    profiles, _ = profile_file(tmp_path, tmp_path)
    settings = profiles["engine"].settings
    destination = tmp_path / "manifest.json"
    emit_manifest(destination, settings, profile_id="engine")
    document = json.loads(destination.read_text())
    tampered = document["vectors"][-1]
    tampered["width"] += 1
    destination.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="unequal dense layouts") as failure:
        check_manifest(destination, settings, profile_id="engine")
    assert tampered["path"] in str(failure.value)


def test_check_manifest_rejects_a_non_f32_vector_the_engine_recorded(tmp_path):
    make_set(tmp_path, **VECTORS)
    override = derived(tmp_path, dtype=np.float16)
    profiles, _ = profile_file(tmp_path, tmp_path, override=override)
    settings = profiles["engine"].settings
    destination = tmp_path / "manifest.json"
    emit_manifest(destination, settings, profile_id="engine")
    with pytest.raises(ValueError, match="needs F32 directions") as failure:
        check_manifest(destination, settings, profile_id="engine")
    assert str(override) in str(failure.value)


def test_check_manifest_refuses_a_manifest_for_another_profile(tmp_path):
    make_set(tmp_path, **VECTORS)
    profiles, _ = profile_file(tmp_path, tmp_path)
    settings = profiles["engine"].settings
    destination = tmp_path / "manifest.json"
    emit_manifest(destination, settings, profile_id="engine")
    message = "was emitted for profile 'engine', not the configured 'other'"
    with pytest.raises(ValueError, match=message):
        check_manifest(destination, settings, profile_id="other")


def test_cli_still_verifies_an_environment_only_deployment(tmp_path, monkeypatch, capsys):
    make_set(tmp_path, **VECTORS)
    monkeypatch.delenv("STUDIO_PROFILES_FILE", raising=False)
    monkeypatch.delenv("STUDIO_BACKEND", raising=False)
    monkeypatch.setenv("STUDIO_VECTOR_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["studio.verify"])
    main()
    output = capsys.readouterr().out
    assert "Profile" not in output
    assert "All 27 vectors have a compatible dense layout of 3 × 4." in output


def test_cli_verifies_the_named_profile_of_a_profiles_deployment(tmp_path, monkeypatch, capsys):
    make_set(tmp_path, **VECTORS)
    profiles, path = profile_file(tmp_path, tmp_path)
    settings = profiles["engine"].settings
    destination = tmp_path / "manifest.json"
    emit_manifest(destination, settings, profile_id="engine")
    monkeypatch.setenv("STUDIO_PROFILES_FILE", str(path))
    monkeypatch.setattr(sys, "argv", ["studio.verify", "--profile", "engine",
                                      "--check-manifest", str(destination)])
    main()
    output = capsys.readouterr().out
    assert "Profile engine: engine-model on ik_llama" in output
    assert "Manifest verified: profile engine resolves 27 vectors" in output


def test_cli_rejects_an_unknown_profile(tmp_path, monkeypatch, capsys):
    _, path = profile_file(tmp_path, tmp_path)
    monkeypatch.setenv("STUDIO_PROFILES_FILE", str(path))
    monkeypatch.setattr(sys, "argv", ["studio.verify", "--profile", "nope"])
    with pytest.raises(SystemExit) as failure:
        main()
    assert failure.value.code == 2
    assert "Unknown profile nope" in capsys.readouterr().err
