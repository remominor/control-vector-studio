"""Check the vectors an engine profile resolves; verify a manifest or smoke-test live."""

import argparse
import asyncio
import os
from pathlib import Path

import httpx

from studio.catalog import AXES, BASALT_AXES
from studio.config import load_profiles
from studio.layouts import (
    check_layouts,
    check_manifest,
    emit_manifest,
    inspect_layout,
    resolved_paths,
)
from studio.main import Settings, Update, build_studio


def check_files(settings):
    """Verify the vector set this profile resolves, ``vector_overrides`` included.

    Every file ik_llama.cpp would load must be readable here, and the whole set must
    share one dense F32 layout, because the engine zero-fills sparse layers through the
    highest layer index of each file it loads together.
    """
    entries = list(resolved_paths(settings))
    layouts = {}
    for _, _, path in entries:
        if path in layouts:
            continue
        if not Path(path).is_file():
            raise ValueError(f"Missing vector file {path}.")
        layouts[path] = inspect_layout(path)
    width, layers = check_layouts(layouts)
    print(f"All {len(entries)} vectors have a compatible dense layout of {width} × {layers}.")
    return width, layers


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
    parser.add_argument("--profile", help="Engine profile to verify; default_profile by default.")
    parser.add_argument("--profiles-file", type=Path,
                        help="Profiles file to read. Defaults to STUDIO_PROFILES_FILE.")
    parser.add_argument("--live", action="store_true", help="Start the model and temporarily change global steering.")
    parser.add_argument("--emit-manifest", type=Path, metavar="PATH",
                        help="On the engine host: record every resolved vector layout in PATH.")
    parser.add_argument("--check-manifest", type=Path, metavar="PATH",
                        help="Verify this profile against a manifest emitted on the engine host.")
    args = parser.parse_args()
    if args.emit_manifest and args.check_manifest:
        parser.error("Use --emit-manifest on the engine host or --check-manifest in Studio.")

    path = args.profiles_file or os.getenv("STUDIO_PROFILES_FILE") or None
    profiles, default_id = load_profiles(Settings.from_env(), Path(path) if path else None)
    profile_id = args.profile or default_id
    if profile_id not in profiles:
        parser.error(f"Unknown profile {profile_id}. Choose one of: {', '.join(profiles)}.")
    settings = profiles[profile_id].settings
    if path:
        print(f"Profile {profile_id}: {settings.model} on {settings.canonical_backend}")

    if settings.canonical_backend != "ik_llama":
        if args.emit_manifest or args.check_manifest:
            parser.error("Vector manifests describe ik_llama.cpp files.")
        if not args.live:
            parser.error("Use --live to verify the Basalt registry and steering.")
    elif args.emit_manifest:
        manifest = emit_manifest(args.emit_manifest, settings, profile_id=profile_id)
        unreadable = [entry for entry in manifest["vectors"] if entry["error"]]
        print(f"Wrote {len(manifest['vectors'])} vector entries to {args.emit_manifest}.")
        if unreadable:
            print(f"WARNING: {len(unreadable)} paths were not readable here, so Studio cannot "
                  "verify them: " + ", ".join(entry["path"] for entry in unreadable))
    elif args.check_manifest:
        check_manifest(args.check_manifest, settings, profile_id=profile_id)
    elif not args.live or settings.check_local_vectors:
        check_files(settings)
    if args.live:
        asyncio.run(smoke_test(settings))


if __name__ == "__main__":
    main()
