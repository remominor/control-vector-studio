import os
import re
import tomllib
import warnings
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

from studio.catalog import AXES


@dataclass(frozen=True)
class Settings:
    url: str = "http://127.0.0.1:8080"
    model: str = "wicked-stuff-vector"
    directory: Path = Path("/mnt/storage/models/gemma4/vectors")
    multi_axis: bool = False
    token: str = ""
    backend: str = "gemma"
    allowed_hosts: tuple[str, ...] = ()
    basalt_directory: Path = Path("/mnt/storage/models/qwen4-35b-a3b/vectors")
    check_local_vectors: bool = True
    basalt_registry_capacity: int = 32
    vector_overrides: dict[str, Path] = field(default_factory=dict)

    @property
    def canonical_backend(self):
        return "ik_llama" if self.backend == "gemma" else self.backend

    @classmethod
    def from_env(cls):
        defaults = cls()
        url = os.getenv("STUDIO_UPSTREAM_URL", defaults.url).rstrip("/")
        backend = os.getenv("STUDIO_BACKEND", defaults.backend)
        if backend not in {"gemma", "ik_llama", "basalt"}:
            raise ValueError("STUDIO_BACKEND must be ik_llama (or gemma) or basalt.")
        default_model = "basalt-qwen4-35b-vector" if backend == "basalt" else defaults.model
        model = os.getenv("STUDIO_MODEL") or default_model
        directory = Path(os.getenv("STUDIO_VECTOR_DIR", str(defaults.directory)))
        check_local_vectors = os.getenv("STUDIO_CHECK_LOCAL_VECTORS", "1") == "1"
        if backend in {"gemma", "ik_llama"} and not check_local_vectors and not directory.is_absolute():
            raise ValueError("STUDIO_VECTOR_DIR must be an absolute path on the ik_llama.cpp host.")
        return cls(
            url=url,
            model=model,
            directory=directory.absolute(),
            multi_axis=(os.getenv("STUDIO_MULTI_AXIS") or ("1" if backend == "basalt" else "0")) == "1",
            check_local_vectors=check_local_vectors,
            basalt_registry_capacity=int(os.getenv("STUDIO_BASALT_REGISTRY_CAPACITY", str(defaults.basalt_registry_capacity))),
            token=os.getenv("STUDIO_UPSTREAM_TOKEN", ""),
            backend=backend,
            basalt_directory=Path(os.getenv("STUDIO_BASALT_VECTOR_DIR", str(defaults.basalt_directory))),
            allowed_hosts=tuple(
                host.strip() for host in os.getenv("STUDIO_ALLOWED_HOSTS", "").split(",") if host.strip()
            ),
        )


PROFILE_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}")
BACKENDS = {"ik_llama", "basalt", "sensorybridge"}


class ProfileConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: str
    model: str
    label: str | None = None
    upstream_url: str | None = None
    upstream_token_env: str | None = None
    vector_directory: Path | None = None
    check_local_vectors: bool = False
    multi_axis: bool | None = None
    registry_capacity: PositiveInt = 32
    shared_target: str | None = None
    adopt_legacy_presets: bool = False
    steering_url: str | None = None
    steering_token_env: str | None = None
    steering_ca_file: Path | None = None
    vector_overrides: dict[str, Path] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_backend(self):
        if self.backend == "gemma":
            self.backend = "ik_llama"
        if self.backend not in BACKENDS:
            raise ValueError("Unknown backend type.")
        if not self.model.strip():
            raise ValueError("A llama-swap model name is required.")
        if self.vector_directory is not None and not self.vector_directory.is_absolute():
            raise ValueError("Vector directories must be absolute engine-host paths.")
        if self.vector_overrides:
            valid = {f"{axis.key}.{part.lower()}" for axis in AXES for part in ("debias", axis.left, axis.right)}
            if self.backend != "ik_llama" or self.vector_overrides.keys() - valid:
                raise ValueError("Overrides must name an ik_llama catalog axis and direction.")
            if any(not path.is_absolute() for path in self.vector_overrides.values()):
                raise ValueError("Vector overrides must be absolute engine-host paths.")
        if self.backend == "sensorybridge":
            if not self.steering_url or not self.steering_url.startswith(("http://", "https://")):
                raise ValueError("SensoryBridge profiles require an http:// or https:// steering_url.")
            if not self.steering_token_env:
                raise ValueError("SensoryBridge profiles require steering_token_env.")
            if self.adopt_legacy_presets:
                raise ValueError("SensoryBridge has no legacy presets.")
        elif any((self.steering_url, self.steering_token_env, self.steering_ca_file)):
            raise ValueError("Bridge connection settings apply only to SensoryBridge.")
        return self


@dataclass(frozen=True)
class Profile:
    id: str
    label: str
    settings: Settings
    targets: tuple[tuple, ...]
    legacy_backend: str | None = None
    steering_url: str | None = None
    steering_token: str | None = None
    steering_ca_file: Path | None = None


def env_value(name):
    value = os.getenv(name, "")
    if not value:
        raise ValueError(f"Required environment variable {name} is empty or unset.")
    return value


def load_profiles(settings, path=None):
    if path is None:
        return {"default": Profile(
            "default", settings.model, settings, (("inference", settings.url, settings.model),),
            legacy_backend=settings.canonical_backend,
        )}, "default"

    with Path(path).open("rb") as stream:
        document = tomllib.load(stream)
    if unknown := document.keys() - {"default_profile", "profiles"}:
        raise ValueError(f"Unknown profile configuration keys: {', '.join(sorted(unknown))}")
    profiles = {}
    adopted = set()
    for profile_id, config in document.get("profiles", {}).items():
        if not PROFILE_ID.fullmatch(profile_id):
            raise ValueError(f"Invalid profile ID: {profile_id}")
        cfg = ProfileConfig.model_validate(config)
        if cfg.adopt_legacy_presets:
            if cfg.backend in adopted:
                raise ValueError(f"Only one profile can adopt legacy {cfg.backend} presets.")
            adopted.add(cfg.backend)
        defaults = Settings()
        url = (cfg.upstream_url or settings.url).rstrip("/")
        target_settings = Settings(
            backend=cfg.backend,
            model=cfg.model,
            url=url,
            token=env_value(cfg.upstream_token_env) if cfg.upstream_token_env else settings.token,
            directory=cfg.vector_directory or defaults.directory,
            basalt_directory=cfg.vector_directory or defaults.basalt_directory,
            check_local_vectors=cfg.check_local_vectors,
            multi_axis=cfg.multi_axis if cfg.multi_axis is not None else cfg.backend != "ik_llama",
            basalt_registry_capacity=cfg.registry_capacity,
            vector_overrides=cfg.vector_overrides,
        )
        steering_url = cfg.steering_url.rstrip("/") if cfg.steering_url else None
        targets = [("inference", url, cfg.model)]
        if steering_url:
            targets.append(("bridge", steering_url))
        if cfg.shared_target:
            targets.append(("alias", cfg.shared_target))
        profiles[profile_id] = Profile(
            profile_id, cfg.label or cfg.model, target_settings, tuple(targets),
            legacy_backend=cfg.backend if cfg.adopt_legacy_presets else None,
            steering_url=steering_url,
            steering_token=env_value(cfg.steering_token_env) if cfg.steering_token_env else None,
            steering_ca_file=cfg.steering_ca_file,
        )
    default_id = document.get("default_profile") or next(iter(profiles), None)
    if default_id not in profiles:
        raise ValueError("Configure at least one profile and select a valid default_profile.")
    for profile_id, profile in profiles.items():
        if (profile.steering_url or "").startswith("http://"):
            warnings.warn(
                f"SensoryBridge profile '{profile_id}' uses plaintext http, so its bearer token is not "
                "protected in transit. Restrict the listener to trusted clients in the engine host "
                "firewall, serve TLS from the bridge with SENSORY_TLS_CERT_FILE and "
                "SENSORY_TLS_KEY_FILE, or point steering_url at an https:// endpoint.",
                stacklevel=2,
            )
    return profiles, default_id
