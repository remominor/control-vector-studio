import math
from dataclasses import asdict
from pathlib import Path

from fastapi import HTTPException

from studio.backends.base import UpstreamError
from studio.backends.ik_llama import Studio
from studio.catalog import BASALT_AXES, BASALT_CONTROLS, BASALT_VECTORS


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
