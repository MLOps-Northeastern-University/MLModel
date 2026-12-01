"""The active model version: fetched from the registry, verified, self-tested, swapped in while serving.

The registry (steps/register.py) keeps each release as <family>/v<N>/ and names the one patients
get in <family>/active.json. ModelHolder serves that version and checks active.json every
ENGINE_REFRESH_SECONDS, so a release or a rollback reaches the engine within a minute, with no
redeploy:

    - A new version is loaded beside the one being served, which keeps answering, and swapped in
      only once it has passed every check. A version that fails stays out; the old one is kept.
    - The version served before stays loaded, so a rollback to it is instant.

The checks, in order: the bundle's model folder matches the SHA-256 in its manifest (export wrote
it, nothing changed it since); harnet10's weights here are the ones it was trained with; the
engine can build every input it needs; and it scores an hour of made-up windows to probabilities
that are finite and add up to 1. The bundles hold no recorded test cases yet, so that last check
shows the model runs as a model should, not that it gives the numbers it gave in training.

    holder = ModelHolder(Settings.from_env())
    holder.start()                  # loads the active version, then checks in the background
    served = holder.get()           # LoadedModel: version, model_id, model, ...
"""

import json
import os
import shutil
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Optional, Tuple

import numpy as np
import pandas as pd

from model_pipeline.core.data import Dataset, Windows
from model_pipeline.core.targets import HOUR_INDEX, PARTICIPANT
from model_pipeline.models import registry as model_registry
from model_pipeline.models.motor_causal_transformer.harnet import WEIGHTS, default_device, feature_cache
from model_pipeline.steps import register
from model_pipeline.steps.export import folder_sha256
from model_pipeline.utils.logging_setup import get_logger
from serving.settings import Settings

logger = get_logger(__name__)

# The inputs the engine can build today (serving/inputs.py). A model needing another is refused.
SUPPORTED_NEEDS = ("windows",)
SELF_TEST_PARTICIPANT = "engine-self-test"
# A version that failed isn't tried again on every check, only after this long (or once another is active).
FAILED_RETRY_SECONDS = 600


class NotReady(RuntimeError):
    """No version is loaded yet: the registry names none, or the one it names can't be served."""


class BundleError(RuntimeError):
    """A version that can't be served: missing, changed since export, or failing its self-test."""


@dataclass(frozen=True)
class LoadedModel:
    """A released version, loaded and checked."""

    version: int
    model_id: str           # e.g. parkinsons-risk-v1, stored with every score it makes
    candidate: str          # the family that trained it: window_logistic, motor_causal_transformer, ...
    model: object           # a model_pipeline Model
    manifest: dict          # the bundle's manifest.json
    stats: dict             # stats.json: the training data's statistics and the drift reference
    loaded_at: str

    @property
    def needs(self) -> Tuple[str, ...]:
        return tuple(self.model.needs)

    @property
    def labels(self) -> Tuple[str, ...]:
        return tuple(self.model.labels)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---- fetching ----------------------------------------------------------------------------------

def fetch_folder(location: str, target: Path) -> None:
    """Copy a folder (local, or a gs:// prefix) to target, which is replaced only once it's complete."""
    fs, root = register._fs(location)
    root = root.rstrip("/")
    # Listed, not looked up: the engine's grants cover a folder's objects and listing it
    # (infra/engine.tf), but not an object named like the bare folder, which isdir looks up first
    # and reads a refusal as "not a folder".
    try:
        remotes = [r for r in fs.find(root) if r.rstrip("/") != root]
    except OSError as exc:
        raise BundleError(f"{location} can't be listed: {exc}") from exc
    if not remotes:
        raise BundleError(f"{location} isn't there")
    tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex[:8]}.part")
    try:
        for remote in remotes:
            local = tmp / remote[len(root):].lstrip("/")
            local.parent.mkdir(parents=True, exist_ok=True)
            fs.get_file(remote, str(local))
        shutil.rmtree(target, ignore_errors=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp.rename(target)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def use_harnet(settings: Settings) -> None:
    """harnet10's weights and its feature cache on this machine, where the model pipeline looks for them."""
    hub = settings.cache_dir / "harnet10"
    if not (hub / WEIGHTS).is_file() and settings.harnet_source:
        fetch_folder(settings.harnet_source, hub)
    if (hub / WEIGHTS).is_file():
        os.environ["MODEL_HARNET_HUB"] = str(hub)
    os.environ["MODEL_FEATURE_CACHE"] = str(settings.cache_dir / "features")


# ---- one version -------------------------------------------------------------------------------

def self_test(model, supported: Iterable[str] = SUPPORTED_NEEDS) -> None:
    """Score an hour of made-up windows; refuse a model that needs what the engine can't build, or misbehaves.

    Raises:
        BundleError: An input it needs can't be built, or its probabilities are broken.
    """
    missing = sorted(set(model.needs) - set(supported))
    if missing:
        raise BundleError(f"{model.family} needs {missing}, which this engine can't build yet "
                          f"(it builds {sorted(supported)})")
    hours = pd.DataFrame({PARTICIPANT: [SELF_TEST_PARTICIPANT], HOUR_INDEX: [0]})
    windows = None
    if "windows" in model.needs:
        spec = model.spec
        rng = np.random.default_rng(0)
        time_s = np.arange(0, 3600, 120.0)                          # 30 windows, every 2 minutes
        signal = (rng.normal(size=(len(time_s), spec.axes, spec.samples)) * 0.01).astype(np.float32)
        windows = {SELF_TEST_PARTICIPANT: Windows(time_s, np.ones(len(time_s), bool), signal)}
    out = model.predict(Dataset(model.spec, hours, pd.DataFrame(index=hours.index), windows=windows))
    for label in model.labels:
        p = np.asarray(out.probs[label], dtype=float)
        if p.shape[0] != 1 or not np.isfinite(p).all() or not np.allclose(p.sum(axis=1), 1.0, atol=1e-6):
            raise BundleError(f"{model.family}'s {label} on the self-test isn't a probability per class: {p.tolist()}")


def load_version(settings: Settings, version: int, supported: Iterable[str] = SUPPORTED_NEEDS) -> LoadedModel:
    """Fetch (once per machine), verify, load and self-test one version.

    Raises:
        BundleError: It can't be served (see the top of this file).
        ModelError: harnet10's weights here aren't the ones it was trained with, or the model won't load.
    """
    folder = settings.cache_dir / "bundles" / settings.family / f"v{version}"
    if not (folder / "manifest.json").is_file():
        fetch_folder(register._join(settings.family_dir, f"v{version}"), folder)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if folder_sha256(folder / "model") != manifest.get("model_sha256"):
        shutil.rmtree(folder, ignore_errors=True)       # fetched again next time, in case the copy broke
        raise BundleError(f"v{version}'s model folder doesn't match the SHA-256 in its manifest")
    use_harnet(settings)
    if manifest.get("harnet10_sha256"):
        feature_cache(default_device(), manifest["harnet10_sha256"])   # raises on other weights
    model = model_registry.load(folder / "model")
    self_test(model, supported)
    stats_file = folder / "stats.json"
    return LoadedModel(version=version, model_id=manifest.get("model_id") or f"{settings.family}-v{version}",
                       candidate=manifest.get("candidate", ""), model=model, manifest=manifest,
                       stats=json.loads(stats_file.read_text(encoding="utf-8")) if stats_file.is_file() else {},
                       loaded_at=_now())


# ---- serving it --------------------------------------------------------------------------------

class ModelHolder:
    """The version being served, and the one before it; swapped as active.json changes."""

    def __init__(self, settings: Settings, supported: Iterable[str] = SUPPORTED_NEEDS,
                 loader: Callable[..., LoadedModel] = load_version):
        self.settings, self.supported, self._loader = settings, tuple(supported), loader
        self._current: Optional[LoadedModel] = None
        self._previous: Optional[LoadedModel] = None
        self._swap = threading.Lock()          # held only to swap the two, so a request never waits on a load
        self._refreshing = threading.Lock()    # one refresh at a time
        self._failed: Optional[Tuple[int, datetime]] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.last_check: Optional[str] = None
        self.last_error: Optional[str] = None

    def get(self) -> LoadedModel:
        """The version to score with.

        Raises:
            NotReady: None is loaded yet.
        """
        current = self._current
        if current is None:
            raise NotReady(self.last_error or "no model loaded yet")
        return current

    @property
    def ready(self) -> bool:
        return self._current is not None

    def refresh(self) -> bool:
        """Serve the version active.json names. True if the version served changed."""
        with self._refreshing:
            try:
                fs, inner = register._fs(self.settings.family_dir)
                fs.invalidate_cache(inner)       # gcsfs keeps what it read; a release must show up
                version = register.active_version(self.settings.family_dir)
            except Exception as exc:                     # the registry unreachable: keep serving what we have
                self.last_error = f"can't read {self.settings.family_dir}/active.json: {exc}"
                logger.error(self.last_error, extra={"event": "registry_unreadable"})
                return False
            self.last_check = _now()
            if version is None:
                self.last_error = f"{self.settings.family_dir} has no active version"
                logger.warning(self.last_error, extra={"event": "no_active_version"})
                return False
            current, previous = self._current, self._previous
            if current is not None and current.version == version:
                return False
            if previous is not None and previous.version == version:
                with self._swap:
                    self._current, self._previous = previous, current
                logger.info("serving %s again (rolled back from v%d)", previous.model_id, current.version,
                            extra={"event": "model_swapped", "version": version, "rollback": True})
                return True
            if self._failed and self._failed[0] == version and \
                    (datetime.now(timezone.utc) - self._failed[1]).total_seconds() < FAILED_RETRY_SECONDS:
                return False
            try:
                loaded = self._loader(self.settings, version, self.supported)
            except Exception as exc:                     # any failure keeps the version being served
                self._failed = (version, datetime.now(timezone.utc))
                served = current.model_id if current else "nothing"
                self.last_error = f"v{version} can't be served: {exc}"
                logger.error("%s; still serving %s", self.last_error, served,
                             extra={"event": "model_refused", "version": version, "serving": served})
                return False
            with self._swap:
                self._previous, self._current = current, loaded
            self._failed, self.last_error = None, None
            logger.info("serving %s (%s, needs %s)", loaded.model_id, loaded.candidate, list(loaded.needs),
                        extra={"event": "model_swapped", "version": version, "rollback": False})
            return True

    def start(self) -> None:
        """Load the active version now, then check for a new one every ENGINE_REFRESH_SECONDS."""
        self.refresh()
        if self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._watch, name="model-refresh", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def _watch(self) -> None:
        while not self._stop.wait(self.settings.refresh_seconds):
            self.refresh()

    def status(self) -> dict:
        """What /v1/model and /readyz report."""
        current, previous = self._current, self._previous
        return {
            "ready": current is not None,
            "model_id": current.model_id if current else None,
            "version": current.version if current else None,
            "candidate": current.candidate if current else None,
            "needs": list(current.needs) if current else [],
            "labels": list(current.labels) if current else [],
            "loaded_at": current.loaded_at if current else None,
            "previous_version": previous.version if previous else None,
            "last_check": self.last_check,
            "last_error": self.last_error,
        }
