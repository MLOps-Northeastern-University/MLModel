"""Every setting of the engine, from environment variables, checked once at start.

Cloud Run gets them from Terraform; a laptop from the shell. A missing or bad value stops the
engine at start with a message naming the variable, not later on the first request.

    MODEL_REGISTRY           the registry's root, a folder or gs://bucket (as steps/register.py reads it)
    ENGINE_MODEL_FAMILY      the registry family to serve                      parkinsons-risk
    ENGINE_HARNET_SOURCE     where harnet10's weights are copied from, a folder or gs:// path
    ENGINE_CACHE_DIR         bundles, harnet10 and its feature cache on this machine   /tmp/engine
    ENGINE_REFRESH_SECONDS   how often active.json is checked for a new version          60
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

from model_pipeline.core.errors import ConfigError

DEFAULT_FAMILY = "parkinsons-risk"
DEFAULT_CACHE_DIR = "/tmp/engine"
DEFAULT_REFRESH_SECONDS = 60
# A refresh more often than this only reads active.json again; less often delays a rollback.
MIN_REFRESH_SECONDS, MAX_REFRESH_SECONDS = 5, 3600


@dataclass(frozen=True)
class Settings:
    registry: str
    family: str
    harnet_source: Optional[str]
    cache_dir: Path
    refresh_seconds: int

    @property
    def family_dir(self) -> str:
        """The served family's folder in the registry: <registry>/<family>."""
        return "/".join([self.registry.rstrip("/"), self.family])

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "Settings":
        """The settings from env (os.environ by default).

        Raises:
            ConfigError: A required variable is missing, or a value is out of range.
        """
        env = os.environ if env is None else env
        registry = (env.get("MODEL_REGISTRY") or "").strip()
        if not registry:
            raise ConfigError("MODEL_REGISTRY isn't set: the registry's folder or gs://bucket")
        family = (env.get("ENGINE_MODEL_FAMILY") or DEFAULT_FAMILY).strip()
        if not family or "/" in family:
            raise ConfigError(f"ENGINE_MODEL_FAMILY must be one registry family name, not {family!r}")
        raw = (env.get("ENGINE_REFRESH_SECONDS") or str(DEFAULT_REFRESH_SECONDS)).strip()
        try:
            refresh = int(raw)
        except ValueError:
            refresh = None
        if refresh is None or not MIN_REFRESH_SECONDS <= refresh <= MAX_REFRESH_SECONDS:
            raise ConfigError(f"ENGINE_REFRESH_SECONDS must be a whole number from {MIN_REFRESH_SECONDS} "
                              f"to {MAX_REFRESH_SECONDS}, not {raw!r}")
        return cls(registry=registry, family=family,
                   harnet_source=(env.get("ENGINE_HARNET_SOURCE") or "").strip() or None,
                   cache_dir=Path(env.get("ENGINE_CACHE_DIR") or DEFAULT_CACHE_DIR),
                   refresh_seconds=refresh)
