"""Check GGUF compatibility locally and optionally smoke-test the configured model."""

import argparse
import asyncio
import re
from pathlib import Path

import httpx
from gguf import GGUFReader

from studio.catalog import AXES, BASALT_AXES
from studio.main import Settings, Update, build_studio


def check_files(directory):
    layouts = set()
    for axis in AXES:
        for part in ("debias", axis.left, axis.right):
            path = Path(axis.path(directory, part))
            widths = set()
            layers = set()
            for tensor in GGUFReader(path).tensors:
                match = re.fullmatch(r"direction\.([1-9][0-9]*)", tensor.name)
                if not match or len(tensor.shape) != 1 or tensor.tensor_type.name != "F32":
                    raise ValueError(f"Invalid direction tensor {tensor.name} in {path.name}")
                widths.add(int(tensor.shape[0]))
                layers.add(int(match.group(1)))
            if len(widths) != 1 or not layers:
                raise ValueError(f"Inconsistent direction tensors in {path.name}")
            # ik_llama.cpp zero-fills sparse layers through the highest index.
            layouts.add((widths.pop(), max(layers)))
    if len(layouts) != 1:
        raise ValueError(f"These vectors would load into unequal dense layouts: {sorted(layouts)}")
    width, layers = layouts.pop()
    print(f"All {len(AXES) * 3} vectors have a compatible dense layout of {width} × {layers}.")


async def smoke_test(settings):
    headers = {"Authorization": f"Bearer {settings.token}"} if settings.token else {}
    async with httpx.AsyncClient(
        base_url=settings.url, headers=headers, timeout=httpx.Timeout(630, connect=10)
    ) as client:
        studio = build_studio(settings, client)
        axes = BASALT_AXES if settings.backend == "basalt" else AXES
        observed = await studio.read(connect=True)
        if observed["status"] != "loaded":
            raise RuntimeError(f"{settings.model} status is {observed['status']}")
        if observed["conflict"]:
            raise RuntimeError("An external vector configuration is active.")
        missing = [name for axis in observed["axes"] for name in axis["missing"]]
        if missing:
            raise RuntimeError(f"Missing vectors: {', '.join(missing)}")
        original = observed["strengths"]
        if sum(bool(strength) for strength in original.values()) > 1 and not settings.multi_axis:
            raise RuntimeError("Enable combined steering for verification so the original settings can be restored.")
        zero = dict.fromkeys(original, 0)

        async def generate(label):
            response = await studio.request("POST", "/v1/chat/completions", json={
                "model": settings.model,
                "messages": [{"role": "user", "content": "Describe a mountain trail in one sentence."}],
                "cache_prompt": False,
                "chat_template_kwargs": {"enable_thinking": False},
                "temperature": 0,
                "max_tokens": 192,
                "stream": False,
            })
            try:
                choice = response["choices"][0]
                content = choice["message"].get("content")
                if choice["finish_reason"] != "error" and isinstance(content, str) and content.strip():
                    print(f"{label}: {content.strip()}")
                    return
            except (KeyError, IndexError, TypeError):
                pass
            raise RuntimeError(f"No completed text response for {label}")

        try:
            if any(original.values()):
                observed = await studio.update(Update(revision=observed["revision"], strengths=zero))
            await generate("Baseline")
            for axis in axes:
                for strength, direction in ((-50, axis.left), (50, axis.right)):
                    observed = await studio.update(Update(
                        revision=observed["revision"],
                        strengths=zero | {axis.key: strength},
                    ))
                    await generate(f"{axis.label} / {direction}")
            if settings.multi_axis:
                combined = zero | {"language": 25, "debias": 25} if settings.backend == "basalt" else dict.fromkeys(zero, 25)
                observed = await studio.update(Update(revision=observed["revision"], strengths=combined))
                await generate("Combined")
            observed = await studio.update(Update(revision=observed["revision"], strengths=zero))
            await generate("After reset")
        finally:
            observed = await studio.read()
            if observed["status"] != "loaded" or observed["conflict"]:
                raise RuntimeError("Unable to safely confirm or restore the original steering. Check the upstream state.")
            if observed["strengths"] != original:
                await studio.update(Update(revision=observed["revision"], strengths=original))
        print("Live smoke test passed. Original steering restored.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Start the model and temporarily change global steering.")
    args = parser.parse_args()
    settings = Settings.from_env()
    if settings.canonical_backend == "ik_llama":
        if not args.live or settings.check_local_vectors:
            check_files(settings.directory)
    elif not args.live:
        parser.error("Use --live to verify the Basalt registry and steering.")
    if args.live:
        asyncio.run(smoke_test(settings))


if __name__ == "__main__":
    main()
