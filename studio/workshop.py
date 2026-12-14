import hashlib
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from gguf import GGMLQuantizationType, GGUFReader, GGUFValueType, GGUFWriter
from pydantic import BaseModel, ConfigDict, Field, StrictInt
from starlette.concurrency import run_in_threadpool

MAX_BYTES = 32 * 1024 * 1024
DIRECTION = re.compile(r"direction\.([1-9][0-9]{0,5})")
SHA256 = re.compile(r"[a-f0-9]{64}")
FLOAT_TYPES = {GGMLQuantizationType.F32, GGMLQuantizationType.F16}
PROVENANCE = {"studio.mask.source_sha256", "studio.mask.start", "studio.mask.end"}


class InvalidGGUF(ValueError):
    pass


class Mask(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: StrictInt = Field(ge=1, le=999999)
    end: StrictInt = Field(ge=1, le=999999)


def inspect_vector(path):
    try:
        reader = GGUFReader(path)
        architecture = reader.get_field("general.architecture")
        if architecture is None or architecture.contents() != "controlvector":
            raise InvalidGGUF("Expected a control-vector GGUF.")
        layers = {}
        for tensor in reader.tensors:
            match = DIRECTION.fullmatch(tensor.name)
            if not match or len(tensor.shape) != 1 or tensor.shape[0] == 0:
                raise InvalidGGUF(f"Invalid direction tensor: {tensor.name}.")
            layer = int(match.group(1))
            if layer in layers:
                raise InvalidGGUF(f"Duplicate layer {layer}.")
            norm = None
            if tensor.tensor_type in FLOAT_TYPES:
                direction = np.asarray(tensor.data, dtype=np.float64)
                if not np.isfinite(direction).all():
                    raise InvalidGGUF(f"Layer {layer} has nonfinite values.")
                norm = float(np.linalg.norm(direction))
            layers[layer] = {"layer": layer, "width": int(tensor.shape[0]),
                             "type": tensor.tensor_type.name, "norm": norm}
        widths = {layer["width"] for layer in layers.values()}
        if len(widths) != 1:
            raise InvalidGGUF("Expected one or more direction tensors with a common width.")
        indices = sorted(layers)
        gaps = [[left + 1, right - 1] for left, right in zip(indices, indices[1:]) if right > left + 1]

        def metadata(key):
            field = reader.get_field(key)
            return field.contents() if field is not None else None

        details = {
            "architecture": "controlvector", "model_hint": metadata("controlvector.model_hint"),
            "declared_layers": metadata("controlvector.layer_count"), "width": widths.pop(),
            "layers": [layers[layer] for layer in indices], "gaps": gaps,
            "maskable": all(tensor.tensor_type in FLOAT_TYPES for tensor in reader.tensors),
        }
        return reader, details
    except InvalidGGUF:
        raise
    except (OSError, TypeError, ValueError, OverflowError, IndexError, KeyError) as exc:
        raise InvalidGGUF("Could not read the GGUF metadata and tensors.") from exc


def masked_vector(source, destination, source_sha256, start, end):
    reader, details = inspect_vector(source)
    if not details["maskable"]:
        raise InvalidGGUF("Layer masking requires F32 or F16 direction tensors.")
    if start > end or not any(start <= layer["layer"] <= end for layer in details["layers"]):
        raise InvalidGGUF("Select an inclusive layer range containing at least one stored direction.")
    writer = GGUFWriter(None, "controlvector", endianess=reader.endianess)
    try:
        for name, field in reader.fields.items():
            if name.startswith("GGUF.") or name in PROVENANCE or name == "general.architecture":
                continue
            if name == "general.alignment":
                writer.add_custom_alignment(reader.alignment)
                continue
            writer.add_key_value(name, field.contents(), field.types[0], field.types[1] if len(field.types) > 1 else None)
        writer.add_string("studio.mask.source_sha256", source_sha256)
        writer.add_key_value("studio.mask.start", start, GGUFValueType.UINT32)
        writer.add_key_value("studio.mask.end", end, GGUFValueType.UINT32)
        for tensor in reader.tensors:
            layer = int(tensor.name.split(".")[1])
            data = tensor.data.copy() if start <= layer <= end else np.zeros_like(tensor.data)
            writer.add_tensor(tensor.name, data, raw_dtype=tensor.tensor_type, tensor_endianess=reader.endianess)
        writer.write_header_to_file(destination)
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()
    return inspect_vector(destination)[1]


def workshop_router(directory):
    router = APIRouter()

    def stored(key):
        if not SHA256.fullmatch(key):
            raise HTTPException(404, "Unknown Workshop artifact.")
        path = directory / f"{key}.gguf"
        if not path.is_file():
            raise HTTPException(404, "Unknown Workshop artifact.")
        return path

    @router.post("/api/workshop/import")
    async def upload(request: Request):
        if request.headers.get("x-studio-action") != "import-vector":
            raise HTTPException(403, "Use the Workshop to import a vector.")
        directory.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        size = 0
        with NamedTemporaryFile(dir=directory, delete=False) as temporary:
            path = Path(temporary.name)
            try:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > MAX_BYTES:
                        raise HTTPException(413, "This Workshop accepts vector files up to 32 MiB.")
                    temporary.write(chunk)
                    digest.update(chunk)
                temporary.flush()
                _, details = await run_in_threadpool(inspect_vector, path)
                key = digest.hexdigest()
                destination = directory / f"{key}.gguf"
                if not destination.exists():
                    path.replace(destination)
                return {"sha256": key, **details}
            except InvalidGGUF as exc:
                raise HTTPException(422, str(exc)) from exc
            finally:
                path.unlink(missing_ok=True)

    @router.post("/api/workshop/{key}/mask")
    async def export(key: str, mask: Mask):
        source = stored(key)
        with NamedTemporaryFile(dir=directory, delete=False) as temporary:
            path = Path(temporary.name)
        try:
            details = await run_in_threadpool(masked_vector, source, path, key, mask.start, mask.end)
            with path.open("rb") as stream:
                derived = hashlib.file_digest(stream, "sha256").hexdigest()
            destination = directory / f"{derived}.gguf"
            if not destination.exists():
                path.replace(destination)
            return {
                "sha256": derived, "source_sha256": key, "start": mask.start, "end": mask.end,
                "download": f"/api/workshop/{derived}/file", **details,
            }
        except InvalidGGUF as exc:
            raise HTTPException(422, str(exc)) from exc
        finally:
            path.unlink(missing_ok=True)

    @router.get("/api/workshop/{key}/file")
    async def download(key: str):
        return FileResponse(stored(key), media_type="application/octet-stream", filename=f"{key}.gguf")

    return router
