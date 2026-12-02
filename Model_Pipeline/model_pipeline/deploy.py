"""Deploys a released model version to the engine, checks it, and rolls back when it fails.

Owner: Ayush (P4) · the deployment plan's F (deploy workflow) and G (smoke test + rollback)

The engine (serving/, a private Cloud Run service) serves whatever version the registry's
active.json names and checks it every minute, so deploying a model is making it active. What this
adds is everything around that switch, run by .github/workflows/deploy.yml:

    1. Make the version active (deploy, rollback), or take the one a training run just made
       active (verify).
    2. Wait until the engine serves it: GET /v1/model names it on several checks in a row. The
       engine refuses a version that fails its own checks (SHA-256, harnet10, self-test,
       reference.json) and says so in last_error; that fails the deploy at once.
    3. Smoke test: put an hour of made-up watch chunks for the patient "deploy-smoke" where the
       Backend puts real ones, score it through POST /v1/score as the Backend would, and check the
       answer: the right version, a worn hour, probabilities that are finite and add up to 1. The
       chunks are deleted afterwards. The engine keeps its record of that hour for 30 days (the
       watch bucket's lifecycle rule); no patient or care-portal view ever reads it.
    4. Any failure puts back the version that was serving before (the last one that passed), and
       checks that one the same way.
    5. Every attempt leaves a deploy record in the registry, <family>/deploys/<time>-v<N>.json: the
       version, whether it went live, the checks, who ran it. One per deploy, as the Backend's
       model_versions has one row per version: the Backend's scoring account can read the registry,
       so it can copy them in.

The engine serves one version to everyone, so a deploy is all or nothing: rollout_percent is 100
for the version that went live and 0 for one that didn't. A partial roll-out would need the engine
to serve two versions by patient, which it doesn't.

    python -m model_pipeline.deploy deploy --version 3     make v3 active, check it, roll back if it fails
    python -m model_pipeline.deploy rollback [--to 2]      the version before the active one (or v2)
    python -m model_pipeline.deploy verify                 check the active version (after a release)
    python -m model_pipeline.deploy history                the deploy records, newest last

Needs MODEL_REGISTRY (gs://... in CI), ENGINE_URL, ENGINE_TOKEN (an ID token for that URL) and
ENGINE_CHUNKS (the watch bucket's chunks/), except history, which needs the registry only.
"""

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Callable, List, Optional

import numpy as np
import requests

from model_pipeline.alerts import notify
from model_pipeline.core.errors import PipelineError
from model_pipeline.steps import register
from model_pipeline.utils.config import load_config
from model_pipeline.utils.logging_setup import get_logger

logger = get_logger(__name__)

SMOKE_PATIENT = "deploy-smoke"          # must never be a real patient's id (the Backend makes those)
DEPLOYS = "deploys"                     # <family>/deploys/: never a version folder (those are v<N>)
WAIT_SECONDS = 600                      # a cold start (up to 4 minutes) plus a refresh (a minute), twice
CHECK_EVERY_SECONDS = 15
IN_A_ROW = 3                            # /v1/model reaches one instance a call; several in a row
SMOKE_TRIES = 4                         # an instance that hasn't refreshed yet answers with the old version
PROB_SUM_TOL = 1e-4                     # the engine rounds each probability to 6 places


class DeployFailed(PipelineError):
    """The version isn't served, or its smoke test failed."""


# ---- the engine -----------------------------------------------------------------------------------

class Engine:
    """The engine's HTTP API, as its Backend callers see it, with an ID token."""

    def __init__(self, url: str, token: str, session: Optional[requests.Session] = None, timeout: int = 150):
        self.url, self.timeout = url.rstrip("/"), timeout
        self.session = session or requests.Session()
        self.session.headers["Authorization"] = f"Bearer {token}"

    def model(self) -> dict:
        """GET /v1/model: what it serves. A 503 (no model yet, or a cold start) still says why, when it can."""
        r = self.session.get(f"{self.url}/v1/model", timeout=self.timeout)
        try:
            body = r.json()
        except ValueError:
            body = {}
        if r.status_code in (401, 403):
            raise DeployFailed(f"the engine refused the call ({r.status_code}): the deploy account needs "
                               "run.invoker on it (infra/deploy_access.tf)")
        if not isinstance(body, dict):
            body = {}
        body.setdefault("ready", False)
        body["http_status"] = r.status_code
        return body

    def score(self, patient: str, side: str, hours: List[datetime]):
        """POST /v1/score. Returns (status code, body, milliseconds)."""
        started = time.perf_counter()
        r = self.session.post(f"{self.url}/v1/score", timeout=self.timeout,
                              json={"patient": {"id": patient, "affected_side": side},
                                    "hours": [h.isoformat() for h in hours]})
        ms = round((time.perf_counter() - started) * 1000)
        try:
            body = r.json()
        except ValueError:
            body = {"detail": r.text[:200]}
        return r.status_code, body, ms


# ---- the smoke test's input ----------------------------------------------------------------------

def smoke_hour(now: datetime) -> datetime:
    """The hour the smoke test scores: two hours back, so it has ended and its grace period too."""
    return now.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0) - timedelta(hours=2)


def put_smoke_chunks(store, hour: datetime) -> int:
    """An hour of made-up wrist movement, worn throughout, as six 10-minute chunks at 100 Hz.

    The phone's format and naming (serving/chunks.py), so the engine reads it as it reads a patient's.
    The same every time (seed 0), so a failure can be tried again by hand on the same input.
    """
    from serving.chunks import encode_chunk     # the engine's own codec, so the two never disagree

    rng = np.random.default_rng(0)
    for k in range(6):
        g = rng.normal(scale=0.05, size=(60_000, 3))
        g[:, 0] -= 0.9                          # gravity, as a wrist at rest reads it
        start = int((hour + timedelta(minutes=10 * k)).timestamp() * 1000)
        store.put(SMOKE_PATIENT, encode_chunk(start, 100, 1000, np.round(g * 1000).astype(np.int16)),
                  worn_minutes=10)
    return 6


def check_scores(body: dict, version: int, hour: datetime) -> dict:
    """What a smoke test's answer must be. Returns its outputs; raises DeployFailed on anything else."""
    if body.get("version") != version:
        raise DeployFailed(f"scored with v{body.get('version')}, not v{version}")
    hours = body.get("hours") or []
    if len(hours) != 1:
        raise DeployFailed(f"{len(hours)} hours in the answer, 1 asked for")
    scored = hours[0]
    if scored.get("hour") and datetime.fromisoformat(scored["hour"]) != hour:
        raise DeployFailed(f"the answer is for {scored['hour']}, {hour.isoformat()} asked for")
    if not scored.get("worn") or not scored.get("worn_windows"):
        raise DeployFailed("the smoke hour came back not worn: the engine cut no worn windows from its chunks")
    for label, rows in (scored.get("probs") or {}).items():
        p = np.asarray(rows, dtype=float)
        if not np.isfinite(p).all() or (p < 0).any() or abs(p.sum() - 1.0) > PROB_SUM_TOL:
            raise DeployFailed(f"{label} isn't a probability per class: {rows}")
    if not scored.get("probs"):
        raise DeployFailed("the answer has no probabilities")
    outputs = {k: scored[k] for k in ("p_off", "p_asleep", "p_any_tremor") if k in scored}
    for name, value in outputs.items():
        if not (isinstance(value, (int, float)) and 0.0 <= value <= 1.0):
            raise DeployFailed(f"{name} is {value!r}, not a probability")
    return {"worn_windows": scored["worn_windows"], "labels": sorted(scored["probs"]), **outputs}


# ---- the records ---------------------------------------------------------------------------------

def _stamp(when: datetime) -> str:
    return when.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def write_record(family_dir: str, record: dict) -> str:
    """Keep one deploy record in the registry. Returns where."""
    location = register._join(family_dir, DEPLOYS, f"{_stamp(datetime.fromisoformat(record['finished_at']))}"
                                                   f"-v{record['version']}.json")
    register._write_json(record, location)
    return location


def records(family_dir: str) -> List[dict]:
    """Every deploy record, oldest first (their names start with the time)."""
    fs, root = register._fs(register._join(family_dir, DEPLOYS))
    fs.invalidate_cache(root)
    if not fs.isdir(root):
        return []
    out = []
    for path in sorted(p for p in fs.ls(root, detail=False) if p.endswith(".json")):
        with fs.open(path, "r", encoding="utf-8") as f:
            out.append(json.load(f))
    return out


def last_live(family_dir: str) -> Optional[dict]:
    """The newest record of a version that went live, or None."""
    live = [r for r in records(family_dir) if r.get("status") == "active"]
    return live[-1] if live else None


def _manifest(family_dir: str, version: int) -> dict:
    try:
        return register._read_json(register._join(family_dir, f"v{version}", "manifest.json"))
    except (OSError, ValueError):
        return {}


def _who() -> dict:
    env = os.environ
    run = env.get("GITHUB_RUN_ID")
    url = (f"{env.get('GITHUB_SERVER_URL', 'https://github.com')}/{env['GITHUB_REPOSITORY']}/actions/runs/{run}"
           if run and env.get("GITHUB_REPOSITORY") else None)
    return {"actor": env.get("GITHUB_ACTOR") or env.get("USER"), "git_sha": env.get("GITHUB_SHA"), "run_url": url}


# ---- a deploy ------------------------------------------------------------------------------------

@dataclass
class Outcome:
    """What a run did: every attempt's record, and whether the version asked for is live."""

    target: int
    ok: bool
    live: Optional[int]
    attempts: List[dict] = field(default_factory=list)


class Deployer:
    def __init__(self, family_dir: str, engine: Optional[Engine], chunk_store, cfg: Optional[dict] = None,
                 sleep: Callable[[float], None] = time.sleep, now: Callable[[], datetime] = None,
                 wait_seconds: int = WAIT_SECONDS, every_seconds: int = CHECK_EVERY_SECONDS):
        self.family_dir, self.engine, self.chunks, self.cfg = family_dir, engine, chunk_store, cfg
        self.sleep, self.now = sleep, now or (lambda: datetime.now(timezone.utc))
        self.wait_seconds, self.every_seconds = wait_seconds, every_seconds

    # -- the two checks --

    def wait_until_served(self, version: int) -> dict:
        """Poll /v1/model until it names this version IN_A_ROW times. Raises DeployFailed if it never does."""
        deadline, in_a_row, status = self.now() + timedelta(seconds=self.wait_seconds), 0, {}
        refused = f"v{version} can't be served"
        while True:
            try:
                status = self.engine.model()
            except requests.RequestException as exc:      # a cold start can drop the connection
                status = {"ready": False, "last_error": f"no answer: {exc}"}
            if (status.get("last_error") or "").startswith(refused):
                raise DeployFailed(f"the engine refused v{version}: {status['last_error']}")
            if status.get("ready") and status.get("version") == version:
                in_a_row += 1
                if in_a_row >= IN_A_ROW:
                    return status
            else:
                in_a_row = 0
            if self.now() >= deadline:
                raise DeployFailed(f"v{version} not served after {self.wait_seconds} s: the engine says version "
                                   f"{status.get('version')}, last error {status.get('last_error')!r}")
            self.sleep(self.every_seconds)

    def smoke(self, version: int) -> dict:
        """Score the made-up hour through /v1/score and check the answer. Raises DeployFailed."""
        hour = smoke_hour(self.now())
        put_smoke_chunks(self.chunks, hour)
        try:
            last = None
            for attempt in range(1, SMOKE_TRIES + 1):
                code, body, ms = self.engine.score(SMOKE_PATIENT, "right", [hour])
                if code == 200 and body.get("version") == version:
                    return {"hour": hour.isoformat(), "ms": ms, "attempts": attempt,
                            **check_scores(body, version, hour)}
                last = f"HTTP {code}: {body.get('detail') or 'scored with v' + str(body.get('version'))}"
                if code not in (200, 429, 500, 502, 503, 504):
                    break                                  # 4xx: asking again gives the same answer
                self.sleep(self.every_seconds)
            raise DeployFailed(f"the smoke test failed: {last}")
        finally:
            try:
                self.chunks.delete_patient(SMOKE_PATIENT)
            except Exception as exc:                      # never hides the result; the next run overwrites them
                logger.warning("smoke chunks not deleted: %s", exc)

    def preflight(self) -> None:
        """Can this run reach the engine and write the smoke chunks? Checked before anything changes, so a
        missing grant or a wrong URL stops the run with the registry as it was, rather than failing the
        checks and rolling back a version that may be fine.

        Raises:
            PipelineError: Either can't be done (the message says which).
        """
        try:
            self.engine.model()             # a 503 is fine here: no model yet, or a cold start
        except DeployFailed as exc:
            raise PipelineError(f"{exc}; nothing changed") from exc
        except requests.RequestException as exc:
            raise PipelineError(f"the engine doesn't answer at {self.engine.url}: {exc}; nothing changed") from exc
        try:
            put_smoke_chunks(self.chunks, smoke_hour(self.now()))
            self.chunks.delete_patient(SMOKE_PATIENT)
        except Exception as exc:
            raise PipelineError(f"the smoke chunks can't be written to {self.chunks.root}: {exc} "
                                f"(infra/deploy_access.tf); nothing changed") from exc

    def check(self, version: int) -> dict:
        """Both checks. Returns what they saw."""
        served = self.wait_until_served(version)
        return {"served": {k: served.get(k) for k in ("model_id", "version", "candidate", "loaded_at")},
                "smoke": self.smoke(version)}

    # -- one attempt, and the run --

    def attempt(self, version: int, action: str, previous: Optional[int]) -> dict:
        """Check a version that is already active, and keep the record of it."""
        started = self.now()
        manifest = _manifest(self.family_dir, version)
        record = {"family": manifest.get("family"), "version": version, "model_id": manifest.get("model_id"),
                  "candidate": manifest.get("candidate"), "mlflow_run_id": manifest.get("mlflow_run_id"),
                  "action": action, "previous_version": previous, "started_at": started.isoformat(), **_who()}
        try:
            checks = self.check(version)
            record.update(status="active", rollout_percent=100, checks=checks, error=None)
        except DeployFailed as exc:
            logger.error("v%d failed its deploy checks: %s", version, exc)
            record.update(status="failed", rollout_percent=0, checks=None, error=str(exc))
        record["finished_at"] = self.now().isoformat()
        record["record"] = write_record(self.family_dir, record)
        return record

    def run(self, action: str, version: Optional[int] = None, force: bool = False) -> Outcome:
        """deploy (version), rollback (to version, or the one before the active one), or verify.

        Raises:
            PipelineError: Nothing to deploy or roll back to, or a version that isn't in the registry.
        """
        available, active = register.versions(self.family_dir), register.active_version(self.family_dir)
        if action == "verify":
            if active is None:
                raise PipelineError(f"{self.family_dir} has no active version to verify")
            live = last_live(self.family_dir)
            if live and live["version"] == active and not force:
                logger.info("v%d is already verified (%s): nothing to do", active, live["finished_at"])
                return Outcome(active, True, active)
            target = active
            # What was live before this release: the last version that passed, else the newest one before it.
            fallback = live["version"] if live and live["version"] != active else \
                max((v for v in available if v < active), default=None)
        elif action == "deploy":
            if version is None:
                raise PipelineError("deploy needs --version")
            target, fallback = version, active
        elif action == "rollback":
            earlier = [v for v in available if active is not None and v < active]
            target = version if version is not None else (earlier[-1] if earlier else None)
            if target is None:
                raise PipelineError("nothing to roll back to: no version before the active one")
            fallback = active
        else:
            raise PipelineError(f"unknown action {action!r}")
        if target not in available:
            raise PipelineError(f"v{target} isn't in the registry ({available})")
        if fallback == target:
            fallback = None
        self.preflight()

        if active != target:
            register.set_active(self.family_dir, target)
            logger.info("%s: v%d is active (was v%s)", action, target, active)
        first = self.attempt(target, action, active if action != "verify" else fallback)
        outcome = Outcome(target, first["status"] == "active", target if first["status"] == "active" else None,
                          [first])
        if outcome.ok or fallback is None:
            return self._report(action, outcome, fallback)

        # It failed: put back what was serving before, and check that too.
        register.set_active(self.family_dir, fallback)
        logger.warning("v%d failed; v%d is active again", target, fallback)
        back = self.attempt(fallback, "auto_rollback", target)
        outcome.attempts.append(back)
        outcome.live = fallback if back["status"] == "active" else None
        return self._report(action, outcome, fallback)

    def _report(self, action: str, outcome: Outcome, fallback: Optional[int]) -> Outcome:
        first = outcome.attempts[0] if outcome.attempts else None
        target = outcome.target
        if outcome.ok:
            smoke = first["checks"]["smoke"]
            subject = f"[MedNOVA model] Deployed v{target}" if action != "rollback" else \
                f"[MedNOVA model] Rolled back to v{target}"
            body = (f"v{target} ({first.get('model_id')}, {first.get('candidate')}) is live on the engine: served on "
                    f"{IN_A_ROW} checks in a row, and the smoke test scored {smoke['worn_windows']} worn windows "
                    f"in {smoke['ms']} ms (p_off {smoke.get('p_off')}).")
            # A training run's release already emailed the team; a deploy or rollback by hand hasn't.
            if action != "verify":
                notify(subject, body + _links(first), self.cfg)
        elif fallback is None:
            subject = f"[MedNOVA model] Deploy of v{target} failed"
            body = f"{first['error']}\n\nThere was no earlier version to go back to: check the engine now."
            notify(subject, body + _links(first), self.cfg)
        else:
            back = outcome.attempts[-1]
            if back["status"] == "active":
                subject = f"[MedNOVA model] Deploy of v{target} failed, rolled back to v{fallback}"
                body = f"v{target}: {first['error']}\n\nv{fallback} is active again and passed the same checks."
            else:
                subject = f"[MedNOVA model] Deploy of v{target} failed, and rolling back to v{fallback} failed too"
                body = (f"v{target}: {first['error']}\nv{fallback}: {back['error']}\n\n"
                        f"active.json names v{fallback}. Check the engine's logs and GET /v1/model now.")
            notify(subject, body + _links(first), self.cfg)
        _summary(outcome)
        return outcome


def _links(record: dict) -> str:
    return f"\n\nRun: {record['run_url']}" if record.get("run_url") else ""


def _summary(outcome: Outcome) -> None:
    """The run's result on the GitHub job page, when there is one."""
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not path:
        return
    lines = ["### Model deploy", "", "| Version | Action | Status | Served | Smoke test | Error |",
             "|---|---|---|---|---|---|"]
    for r in outcome.attempts:
        smoke = (r.get("checks") or {}).get("smoke") or {}
        served = ((r.get("checks") or {}).get("served") or {}).get("model_id") or "—"
        test = f"{smoke['worn_windows']} windows, {smoke['ms']} ms, p_off {smoke.get('p_off')}" if smoke else "—"
        lines.append(f"| v{r['version']} | {r['action']} | **{r['status']}** | {served} | {test} | "
                     f"{(r.get('error') or '—').replace('|', '/')} |")
    lines += ["", f"Live now: v{outcome.live}" if outcome.live else "**No version passed its checks.**"]
    with open(path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ---- the command ---------------------------------------------------------------------------------

def _required(name: str) -> str:
    value = (os.environ.get(name) or "").strip()
    if not value:
        raise PipelineError(f"{name} isn't set")
    return value


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Deploy, roll back or verify a model version on the engine")
    parser.add_argument("action", choices=["deploy", "rollback", "verify", "history"])
    parser.add_argument("--version", "--to", dest="version", type=int, default=None,
                        help="deploy: the version to deploy; rollback: the version to go back to")
    parser.add_argument("--force", action="store_true", help="verify a version even if it already passed")
    parser.add_argument("--config", default=None, help="Path to a config YAML")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    root = os.environ.get("MODEL_REGISTRY") or cfg["resolved_paths"]["registry_dir"]
    family_dir = register._join(root, cfg["export"]["family"])
    try:
        if args.action == "history":
            for r in records(family_dir):
                print(f"{r['finished_at']}  v{r['version']:<3} {r['action']:<13} {r['status']:<7} "
                      f"{r.get('actor') or ''}  {r.get('error') or ''}")
            print(f"active: v{register.active_version(family_dir)}")
            return 0
        from serving.chunks import ChunkStore
        engine = Engine(_required("ENGINE_URL"), _required("ENGINE_TOKEN"))
        outcome = Deployer(family_dir, engine, ChunkStore(_required("ENGINE_CHUNKS")), cfg).run(
            args.action, args.version, args.force)
    except PipelineError as exc:
        print(f"Deploy: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"target": outcome.target, "ok": outcome.ok, "live": outcome.live}))
    return 0 if outcome.ok else 1


if __name__ == "__main__":
    sys.exit(main())
