"""Every setting of the engine, from environment variables, checked once at start.

Cloud Run gets them from Terraform; a laptop from the shell. A missing or bad value stops the
engine at start with a message naming the variable, not later on the first request.

    MODEL_REGISTRY           the registry's root, a folder or gs://bucket (as steps/register.py reads it)
    ENGINE_MODEL_FAMILY      the registry family to serve                      parkinsons-risk
    ENGINE_HARNET_SOURCE     where harnet10's weights are copied from, a folder or gs:// path
    ENGINE_CACHE_DIR         bundles, harnet10 and its feature cache on this machine   /tmp/engine
    ENGINE_REFRESH_SECONDS   how often active.json is checked for a new version          60
    ENGINE_CHUNKS            the watch chunks' store, a folder or gs:// (the Backend writes it)
    ENGINE_STORE             where each patient-hour's record is kept, a folder or gs://
    ENGINE_GRACE_MINUTES     how long after an hour ends its late chunks are waited for     15

The two stores are needed to serve (Settings.from_env(serving=True)); the loader alone needs neither.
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
DEFAULT_GRACE_MINUTES = 15          # the Backend's scoring_grace_minutes, which it replaces
MAX_GRACE_MINUTES = 120


@dataclass(frozen=True)
class Settings:
    registry: str
    family: str
    harnet_source: Optional[str]
    cache_dir: Path
    refresh_seconds: int
    chunks: Optional[str] = None
    store: Optional[str] = None
    grace_minutes: int = DEFAULT_GRACE_MINUTES

    @property
    def family_dir(self) -> str:
        """The served family's folder in the registry: <registry>/<family>."""
        return "/".join([self.registry.rstrip("/"), self.family])

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None, serving: bool = False) -> "Settings":
        """The settings from env (os.environ by default).

        Args:
            serving: Also require the chunk and record stores, as the API does.

        Raises:
            ConfigError: A required variable is missing, or a value is out of range.
        """
        env = os.environ if env is None else env
        chunks = (env.get("ENGINE_CHUNKS") or "").strip() or None
        store = (env.get("ENGINE_STORE") or "").strip() or None
        if serving:
            for name, value in (("ENGINE_CHUNKS", chunks), ("ENGINE_STORE", store)):
                if not value:
                    raise ConfigError(f"{name} isn't set: a folder or gs:// path")
        grace = _whole(env, "ENGINE_GRACE_MINUTES", DEFAULT_GRACE_MINUTES, 0, MAX_GRACE_MINUTES)
        registry = (env.get("MODEL_REGISTRY") or "").strip()
        if not registry:
            raise ConfigError("MODEL_REGISTRY isn't set: the registry's folder or gs://bucket")
        family = (env.get("ENGINE_MODEL_FAMILY") or DEFAULT_FAMILY).strip()
        if not family or "/" in family:
            raise ConfigError(f"ENGINE_MODEL_FAMILY must be one registry family name, not {family!r}")
        refresh = _whole(env, "ENGINE_REFRESH_SECONDS", DEFAULT_REFRESH_SECONDS, MIN_REFRESH_SECONDS,
                         MAX_REFRESH_SECONDS)
        return cls(registry=registry, family=family,
                   harnet_source=(env.get("ENGINE_HARNET_SOURCE") or "").strip() or None,
                   cache_dir=Path(env.get("ENGINE_CACHE_DIR") or DEFAULT_CACHE_DIR),
                   refresh_seconds=refresh, chunks=chunks, store=store, grace_minutes=grace)


def _whole(env: Mapping[str, str], name: str, default: int, low: int, high: int) -> int:
    raw = (env.get(name) or str(default)).strip()
    try:
        value = int(raw)
    except ValueError:
        value = None
    if value is None or not low <= value <= high:
        raise ConfigError(f"{name} must be a whole number from {low} to {high}, not {raw!r}")
    return value
