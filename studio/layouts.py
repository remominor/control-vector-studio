"""Dense-layout facts for the vector set a profile resolves, and their compatibility.

ik_llama.cpp zero-fills the sparse layers of every vector it loads through the highest
``direction.<n>`` index, so all vectors of one steering set must agree on a single dense
(width, highest layer) layout of F32 tensors. ``resolve_vector_paths`` reproduces the
path resolution ``studio.backends.ik_llama.Studio.configure_axes`` performs, so a check
covers the files the engine will actually load, ``vector_overrides`` included.

A Studio that cannot read the inference host's filesystem exchanges the same facts
instead: ``emit_manifest`` records them for every resolved path on the engine host, and
``check_manifest`` validates a locally configured profile against that recording.
"""

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from gguf import GGUFReader

from studio.catalog import AXES

DIRECTION = re.compile(r"direction\.([1-9][0-9]*)")
UNREADABLE = (OSError, TypeError, ValueError, OverflowError, IndexError, KeyError)
MANIFEST_FORMAT = "studio-vector-manifest"
MANIFEST_VERSION = 1
LAYOUT_FIELDS = ("width", "layers", "dtype", "tensors", "f32")


@dataclass(frozen=True)
class VectorLayout:
    """Layout facts of one control-vector file, as recorded in a manifest entry."""

    width: int      # embedding width shared by every direction tensor
    layers: int     # highest direction.<n> index, which ik_llama.cpp zero-fills to
    dtype: str      # direction tensor dtype name, or "mixed" when they differ
    tensors: int    # number of direction tensors in the file
    f32: bool       # every direction tensor is 1-D and F32

    def as_json(self):
        return asdict(self)

    @classmethod
    def from_json(cls, data, path):
        """Rebuild one manifest entry, or explain which recorded fact is unusable."""
        if not isinstance(data, dict):
            raise ValueError(f"The manifest entry for {path} is not an object.")
        if missing := [key for key in LAYOUT_FIELDS if key not in data]:
            raise ValueError(f"The manifest entry for {path} is missing {', '.join(missing)}.")
        width, layers, tensors = data["width"], data["layers"], data["tensors"]
        dtype, f32 = data["dtype"], data["f32"]
        counts = (width, layers, tensors)
        positive = all(isinstance(value, int) and not isinstance(value, bool) and value > 0
                       for value in counts)
        if not positive or not isinstance(dtype, str) or not isinstance(f32, bool):
            raise ValueError(f"The manifest entry for {path} has invalid layout facts.")
        return cls(width=width, layers=layers, dtype=dtype, tensors=tensors, f32=f32)


def inspect_layout(path, *, require_f32=True):
    """Return the dense-layout facts of one control-vector GGUF.

    Direction tensors must be named ``direction.<layer>`` with a single dimension, and
    unreadable files or files whose tensors disagree on the width are rejected. Only
    ``emit_manifest`` sets ``require_f32`` off, so that one file the engine would refuse
    is recorded with its dtype instead of costing the whole manifest.
    """
    path = Path(path)
    try:
        tensors = list(GGUFReader(path).tensors)
    except UNREADABLE as exc:
        raise ValueError(f"Could not read the vector file {path}: {exc}") from exc
    widths, layers, dtypes = set(), set(), set()
    for tensor in tensors:
        match = DIRECTION.fullmatch(tensor.name)
        invalid = not match or len(tensor.shape) != 1
        if invalid or (require_f32 and tensor.tensor_type.name != "F32"):
            raise ValueError(f"Invalid direction tensor {tensor.name} in {path}")
        widths.add(int(tensor.shape[0]))
        layers.add(int(match.group(1)))
        dtypes.add(tensor.tensor_type.name)
    if len(widths) != 1 or not layers:
        raise ValueError(f"Inconsistent direction tensors in {path}")
    dtype = dtypes.pop() if len(dtypes) == 1 else "mixed"
    return VectorLayout(width=widths.pop(), layers=max(layers), dtype=dtype,
                        tensors=len(tensors), f32=dtype == "F32")


def catalog_parts(axis):
    """The three files ik_llama.cpp registers per axis: debias, left, and right."""
    return ("debias", axis.left, axis.right)


def resolve_vector_paths(settings):
    """Map every catalog axis to the engine-host paths ik_llama.cpp would load.

    This mirrors ``studio.backends.ik_llama.Studio.configure_axes``, including
    ``Settings.vector_overrides`` entries keyed like ``language.simple``.
    """
    return {
        axis.key: {
            part: str(settings.vector_overrides.get(
                f"{axis.key}.{part.lower()}", axis.path(settings.directory, part),
            ))
            for part in catalog_parts(axis)
        }
        for axis in AXES
    }


def resolved_paths(settings):
    """Yield ``(axis key, direction, path)`` for the configured set, in catalog order."""
    paths = resolve_vector_paths(settings)
    for axis in AXES:
        for part in catalog_parts(axis):
            yield axis.key, part, paths[axis.key][part]


def check_layouts(layouts):
    """Enforce one shared F32 dense layout across a whole vector set.

    ``layouts`` maps an engine-host path to its facts. Returns ``(width, layers)`` and
    names the offending files when the set would load into unequal layouts.
    """
    for path, layout in layouts.items():
        if not layout.f32:
            raise ValueError(
                f"Vector {path} is {layout.dtype}, but ik_llama.cpp needs F32 directions."
            )
    by_layout = {}
    for path, layout in layouts.items():
        by_layout.setdefault((layout.width, layout.layers), []).append(path)
    if len(by_layout) != 1:
        # Report the layouts at a glance, then name every file outside the majority one.
        groups = sorted(by_layout.items(), key=lambda item: (-len(item[1]), item[0]))
        counts = ", ".join(f"{width} × {layers}: {len(paths)}"
                           for (width, layers), paths in groups)
        offenders = ", ".join(
            f"{path} is {layouts[path].width} × {layouts[path].layers}"
            for _, paths in groups[1:] for path in sorted(paths)
        )
        raise ValueError(f"These vectors would load into unequal dense layouts ({counts}). "
                         f"Offending files: {offenders}")
    return next(iter(by_layout))


def _manifest_entry(path, *, layout=None, size=None, error=None):
    facts = layout.as_json() if layout is not None else dict.fromkeys(LAYOUT_FIELDS, None)
    return {"path": str(path), "bytes": size, **facts, "error": error}


def emit_manifest(destination, settings, *, profile_id):
    """Record the layout of every resolved vector file that is readable here.

    Run this on the engine host, where ik_llama.cpp opens the files. The manifest is
    JSON: the profile ID and model, then one entry per unique resolved path holding its
    ``width``, ``layers``, ``dtype``, ``tensors``, ``f32`` and file ``bytes`` — or an
    ``error`` when the file was not readable here, which keeps the rest of the manifest
    usable. ``check_manifest`` consumes it on a Studio that cannot read the engine host.
    """
    manifest = {
        "format": MANIFEST_FORMAT,
        "version": MANIFEST_VERSION,
        "profile": profile_id,
        "model": settings.model,
        "vectors": [],
    }
    seen = set()
    for _, _, path in resolved_paths(settings):
        if path in seen:
            continue
        seen.add(path)
        try:
            layout = inspect_layout(path, require_f32=False)
            entry = _manifest_entry(path, layout=layout, size=Path(path).stat().st_size)
        except (ValueError, OSError) as exc:
            entry = _manifest_entry(path, error=str(exc))
        manifest["vectors"].append(entry)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def check_manifest(manifest_path, settings, *, profile_id):
    """Validate a locally configured profile against a manifest from the engine host.

    No vector file is opened here: the profile's resolved paths must each appear in the
    manifest with the same layout, so the check works where Studio cannot read the
    engine filesystem. Both sides resolve engine-host paths, so a profile that drifted
    away from what the engine recorded counts as a missing entry. Every mismatch is
    named in one error. Returns ``(width, layers)``.
    """
    manifest_path = Path(manifest_path)
    try:
        document = json.loads(manifest_path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"Could not read the compatibility manifest {manifest_path}: {exc}"
        ) from exc
    if not isinstance(document, dict) or document.get("format") != MANIFEST_FORMAT:
        raise ValueError(f"{manifest_path} is not a Control Vector Studio compatibility manifest.")
    if document.get("version") != MANIFEST_VERSION:
        raise ValueError(
            f"{manifest_path} is manifest version {document.get('version')}, but this "
            f"Studio reads version {MANIFEST_VERSION}."
        )
    for field, expected in (("profile", profile_id), ("model", settings.model)):
        if document.get(field) != expected:
            raise ValueError(
                f"{manifest_path} was emitted for {field} {document.get(field)!r}, "
                f"not the configured {expected!r}."
            )
    vectors = document.get("vectors")
    if not isinstance(vectors, list):
        raise ValueError(f"{manifest_path} has no vector entries.")
    entries = {}
    for item in vectors:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            raise ValueError(f"{manifest_path} has a vector entry without a path.")
        entries.setdefault(item["path"], item)

    count, layouts, problems = 0, {}, []
    for _, _, path in resolved_paths(settings):
        count += 1
        if path not in entries:
            problems.append(f"{path} is missing from the manifest.")
            continue
        entry = entries[path]
        if entry.get("error"):
            problems.append(f"{path} was not readable on the engine host: {entry['error']}")
            continue
        try:
            layouts[path] = VectorLayout.from_json(entry, path)
        except ValueError as exc:
            problems.append(str(exc))
    if problems:
        raise ValueError("The engine manifest does not match this profile. " + " ".join(problems))
    width, layers = check_layouts(layouts)
    print(
        f"Manifest verified: profile {profile_id} resolves {count} vectors to a dense "
        f"layout of {width} × {layers}."
    )
    return width, layers
