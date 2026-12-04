"""Scoring a patient's hours with the served model, from their chunks and what's kept of past hours.

    scorer = Scorer(holder, ChunkStore(...), store_root="gs://.../engine-store")
    result = scorer.score(Patient(id, affected_side="right"), hours=[...], now=now)

For each call:

    1. The hours asked for, and any between them, are cut from their chunks (serving/windows.py).
       The current hour can be asked for before it ends: it's scored on the windows so far, marked
       not final, and asked for again later (that's how the pace setting gets an hour-so-far score).
    2. The orientation is decided per wear bout across those hours and the day before them (or the
       baseline's whole window), from what's kept of each past hour.
    3. A model with the patient baseline gets the past window_h hours as kept sums (Dataset.history),
       which score exactly as their windows would (models/patient_baseline.py). A past hour whose
       sums are missing, or were computed with an orientation its bout no longer has, is cut and
       featurised again first.
    4. A model that reads events and patients (the transformer) also gets the hours of past it scores
       with (its score_past_h), the doses (as LEDD, serving/doses.py: a drug the table doesn't know is
       left out, with a warning, and the hour still scored) and check-ins the Backend sent, and the
       patient's DBS (not set: no) with the watch on the more affected side, as the app has it worn.
    5. The model scores the hours; each comes back with its probabilities and the summaries the
       model pipeline defines (P(OFF) if awake, P(asleep), P(any tremor)). A model that scores
       10-s windows also gives each worn window's P(OFF) if awake and P(asleep), so the care
       portal's timeline can be zoomed in down to a single window.
    6. Every hour that has ended (plus the grace period) is kept with its sums, so it's the past of
       the next call and never cut again unless a late chunk arrives for it.

A patient's calls run one at a time in this process (the feature cache is per patient); different
patients' run side by side.
"""

import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from model_pipeline.core.data import PATIENT_COLUMNS, Dataset, Windows
from model_pipeline.core.targets import ASLEEP, HOUR_INDEX, PARTICIPANT, TREMOR_SCORES, state_group
from model_pipeline.models import patient_baseline
from model_pipeline.utils.logging_setup import get_logger
from serving.chunks import ChunkStore
from serving.doses import Dose, check_in_events, dose_events, within
from serving.loader import LoadedModel, ModelHolder
from serving.store import HourRecord, HourStore, store_key
from serving.windows import HourWindows, config_key, cut_hour, data_config, orient, turned_by_window, windows_of

logger = get_logger(__name__)

HOUR = timedelta(hours=1)
SIDES = ("left", "right")
MAX_HOURS = 72                  # hours one call may ask for
MAX_EVENTS = 2000               # doses, and check-ins, one call may send
ORIENTATION_CONTEXT_H = 24      # past hours the orientation looks at, for a model without the baseline
READERS = 16                    # past hours read from the store at once


class ScoringError(ValueError):
    """A request the engine can't score as asked: no hours, too many, or in the future."""


class InputsMissing(ScoringError):
    """The patient's record lacks something the model needs (the affected side)."""


@dataclass(frozen=True)
class Patient:
    id: str
    affected_side: Optional[str] = None      # "left" or "right": the watch is on the more affected side
    dbs: Optional[bool] = None               # deep brain stimulation; not set is scored as no


@dataclass(frozen=True)
class CheckIn:
    answered_at: datetime
    kinesia: Optional[int] = None            # -3 to 3
    tremor: Optional[int] = None             # 0 to 2


@dataclass(frozen=True)
class HourScore:
    hour: datetime
    final: bool                              # the hour had ended (plus grace) when scored
    worn_windows: int
    probs: Optional[Dict[str, List[float]]]  # per label, per class; None for an hour with no worn window
    # p_off, p_dyskinetic, p_asleep, p_any_tremor and tremor_score (the expected diary tremor, 0 to 2),
    # as the labels allow
    outputs: Dict[str, float]
    # Each worn window of the hour, for a model that scores windows: "t" its start in seconds into
    # the hour, and as the labels allow "p_off", "p_dyskinetic", "p_asleep", "p_any_tremor" and
    # "tremor" (the expected diary tremor, 0 to 2). None for a model that doesn't.
    windows: Optional[Dict[str, list]] = None

    def to_dict(self) -> dict:
        return {"hour": self.hour.isoformat(), "final": self.final, "worn": self.probs is not None,
                "worn_windows": self.worn_windows, "probs": self.probs, **self.outputs,
                "windows": self.windows}


@dataclass(frozen=True)
class ScoreResult:
    model_id: str
    version: int
    candidate: str
    hours: List[HourScore]

    def to_dict(self) -> dict:
        return {"model_id": self.model_id, "version": self.version, "candidate": self.candidate,
                "hours": [h.to_dict() for h in self.hours]}


def floor_hour(when: datetime) -> datetime:
    if when.tzinfo is None:
        raise ScoringError(f"{when} has no time zone; send UTC times")
    return when.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)


class Scorer:
    def __init__(self, holder: ModelHolder, chunks: ChunkStore, store_root: str, grace_minutes: int = 15,
                 cfg: Optional[dict] = None, memory_records: int = 20_000):
        self.holder, self.chunks, self.store_root = holder, chunks, store_root
        self.grace = timedelta(minutes=grace_minutes)
        self.cfg = cfg or data_config()
        self._config_key = config_key(self.cfg)
        self._memory_records = memory_records
        self._stores: Dict[str, HourStore] = {}
        self._locks: Dict[str, threading.Lock] = defaultdict(threading.Lock)
        self._guard = threading.Lock()

    def store_for(self, served: LoadedModel) -> HourStore:
        spec = served.model.spec
        key = store_key(served.manifest.get("harnet10_sha256"), spec.version if spec else 0, self._config_key)
        with self._guard:
            if key not in self._stores:
                self._stores[key] = HourStore(self.store_root, key, self._memory_records)
            return self._stores[key]

    def _lock_for(self, patient: str) -> threading.Lock:
        with self._guard:
            return self._locks[patient]

    def score(self, patient: Patient, hours: Sequence[datetime], now: Optional[datetime] = None,
              doses: Sequence[Dose] = (), check_ins: Sequence[CheckIn] = ()) -> ScoreResult:
        """Score these hours of the patient's (UTC hour starts; the current one may be included), with the
        doses and check-ins the Backend sent, for a model that reads them.

        Raises:
            NotReady: No model is loaded.
            InputsMissing: The patient's record lacks what the model needs.
            ScoringError: No hours, more than MAX_HOURS, or one that hasn't started.
        """
        now = now or datetime.now(timezone.utc)
        served = self.holder.get()
        if "windows" in served.needs and patient.affected_side not in SIDES:
            raise InputsMissing("the patient's affected side isn't set (left or right): the watch's "
                                "orientation depends on it")
        wanted = sorted({floor_hour(h) for h in hours})
        if not wanted:
            raise ScoringError("no hours to score")
        if len(wanted) > MAX_HOURS:
            raise ScoringError(f"{len(wanted)} hours asked for; at most {MAX_HOURS} a call")
        if wanted[-1] > floor_hour(now):
            raise ScoringError(f"{wanted[-1].isoformat()} hasn't started yet")
        with self._lock_for(patient.id):
            return self._score(served, patient, wanted, now, doses, check_ins)

    # ---- one call --------------------------------------------------------------------------------

    def _final(self, hour: datetime, now: datetime) -> bool:
        return hour + HOUR + self.grace <= now

    def _cut(self, patient: Patient, hour: datetime) -> HourWindows:
        refs = self.chunks.hour(patient.id, hour)
        return cut_hour(hour, [(ref, self.chunks.read(ref)) for ref in refs], self.cfg)

    def _score(self, served: LoadedModel, patient: Patient, wanted: List[datetime], now: datetime,
               doses: Sequence[Dose] = (), check_ins: Sequence[CheckIn] = ()) -> ScoreResult:
        model, store, pid = served.model, self.store_for(served), patient.id
        settings = patient_baseline.check_settings(model.params.get("baseline"))
        window_h = settings["window_h"] if settings["mode"] != "none" else 0
        # Hours of past the model scores each hour with (the transformer's score_past_h), given as windows.
        lead_h = int(model.params.get("score_past_h") or 0) if "events" in model.needs else 0
        first, last = wanted[0], wanted[-1]
        # Every hour from the first asked for to the last is cut: the ones between still feed the baseline.
        span = [first + HOUR * k for k in range(int((last - first) / HOUR) + 1)]
        lead = [first - HOUR * k for k in range(lead_h, 0, -1)]
        context_h = max(window_h, ORIENTATION_CONTEXT_H, lead_h)
        past = [first - HOUR * k for k in range(context_h, 0, -1)]
        cut = {hour: self._cut(patient, hour) for hour in span}

        # What's kept of the past hours; an hour never seen is cut now (and kept once final).
        with ThreadPoolExecutor(READERS) as pool:
            kept = dict(zip(past, pool.map(lambda h: store.get(pid, h), past)))
        for hour, record in kept.items():
            if record is None:
                cut[hour] = self._cut(patient, hour)

        def meta(hour):
            source = cut[hour] if hour in cut else kept[hour]     # not `or`: an hour with no windows is falsy
            return hour, source.time_s, source.worn, source.mean

        turned = dict(zip(past + span, turned_by_window([meta(h) for h in past + span], self.cfg)))

        # The baseline's past: kept sums, recomputed for hours missing them or oriented differently since.
        history_hours = past[len(past) - window_h:] if window_h else []
        sums: Dict[datetime, tuple] = {}
        stale = [h for h in history_hours
                 if kept.get(h) is None or not kept[h].sums_valid_for(turned[h], patient.affected_side)]
        if stale:
            for hour in stale:
                if hour not in cut:
                    cut[hour] = self._cut(patient, hour)
            sums.update(self._sums(model, pid, [cut[h] for h in stale], turned, patient.affected_side))
        for hour in history_hours:
            if hour not in sums:
                record = kept[hour]
                sums[hour] = (record.count, record.s1, record.s2)

        for hour in lead:
            if hour not in cut:
                cut[hour] = self._cut(patient, hour)
        given = lead + span                          # the hours whose windows the model reads
        origin = min(history_hours[0] if history_hours else first, given[0])
        history = self._history(sums, history_hours, origin) if window_h else None
        windows = windows_of([cut[h] for h in given],
                             [orient(cut[h].signal, turned[h], patient.affected_side, self.cfg) for h in given],
                             origin)
        table = pd.DataFrame({PARTICIPANT: [pid] * len(wanted),
                              HOUR_INDEX: [int((h - origin) / HOUR) for h in wanted]})
        events, patients = None, None
        if "events" in model.needs:
            events = self._events(served, pid, doses, check_ins, origin, given[0])
        if "patients" in model.needs:
            patients = pd.DataFrame({PARTICIPANT: [pid], "more_affected_side": [True],
                                     "dbs": [bool(patient.dbs)]}, columns=list(PATIENT_COLUMNS))
        data = Dataset(model.spec, table, pd.DataFrame(index=table.index),
                       windows={pid: windows} if "windows" in model.needs else None,
                       events=events, patients=patients,
                       history={pid: history} if history is not None else None)
        out = model.predict(data)

        # Keep every ended hour (cut now) with its sums, as the past of the next call.
        span_sums = self._span_sums(model, pid, windows, span, origin)
        for hour, hw in cut.items():
            if not self._final(hour, now):
                continue
            hour_sums = span_sums.get(hour) or sums.get(hour)
            store.put(pid, HourRecord(hour=hour, time_s=hw.time_s, worn=hw.worn, mean=hw.mean, chunks=hw.chunks,
                                      final=True, turned=turned[hour], side=patient.affected_side,
                                      count=hour_sums[0] if hour_sums else None,
                                      s1=hour_sums[1] if hour_sums else None,
                                      s2=hour_sums[2] if hour_sums else None))
        by_hour = _windows_by_hour(out, pid, origin, wanted)
        scores = [self._hour_score(out, i, hour, int(cut[hour].worn.sum()), now, by_hour.get(hour))
                  for i, hour in enumerate(wanted)]
        logger.info("scored %d hour(s) of %s with %s", len(scores), pid, served.model_id,
                    extra={"event": "hours_scored", "patient": pid, "model_id": served.model_id,
                           "hours": len(scores), "final": sum(s.final for s in scores)})
        return ScoreResult(served.model_id, served.version, served.candidate, scores)

    # ---- pieces ----------------------------------------------------------------------------------

    def _events(self, served: LoadedModel, pid: str, doses: Sequence[Dose], check_ins: Sequence[CheckIn],
                origin: datetime, first_hour: datetime) -> pd.DataFrame:
        """The doses (with LEDD) and check-ins as the model's events, from the first window read on (a dose
        up to its marked span before it too: its mark reaches into the windows)."""
        dose_rows, skipped = dose_events(doses, served.ledd, origin, pid) if served.ledd is not None \
            else (dose_events([], None, origin, pid)[0], [])
        for item in skipped:
            logger.warning("%s: a dose of %r left out (%s); the hour is scored without it", pid, item["name"],
                           item["reason"], extra={"event": "dose_left_out", "patient": pid, "reason": item["reason"]})
        answers = check_in_events([(c.answered_at, c.kinesia, c.tremor) for c in check_ins], origin, pid)
        first_s = (first_hour - origin).total_seconds()
        span_s = float(served.model.params.get("dose_span_s") or 0)
        parts = [frame for frame in (within(dose_rows, first_s, span_s), within(answers, first_s)) if len(frame)]
        if not parts:
            return dose_rows.iloc[:0]
        return pd.concat(parts, ignore_index=True).sort_values("time_s", kind="stable").reset_index(drop=True)

    def _sums(self, model, pid, hours: List[HourWindows], turned, side) -> Dict[datetime, tuple]:
        """These hours' feature sums, featurised in one go, as {hour: (count, s1, s2)}."""
        origin = hours[0].hour
        windows = windows_of(hours, [orient(h.signal, turned[h.hour], side, self.cfg) for h in hours], origin)
        return self._rows(model.baseline_sums(pid, windows), [h.hour for h in hours], origin)

    def _span_sums(self, model, pid, windows: Windows, span, origin) -> Dict[datetime, tuple]:
        """The scored hours' sums, from the windows just scored (the feature cache already has them)."""
        return self._rows(model.baseline_sums(pid, windows), span, origin)

    @staticmethod
    def _rows(hour_sums, hours, origin) -> Dict[datetime, tuple]:
        if hour_sums is None:
            return {}
        out = {}
        for hour in hours:
            row = int((hour - origin) / HOUR) - hour_sums.first_hour
            if 0 <= row < hour_sums.hours:
                out[hour] = (float(hour_sums.count[row]), hour_sums.s1[row], hour_sums.s2[row])
            else:                                    # an hour with no worn window
                out[hour] = (0.0, np.zeros(hour_sums.n_features), np.zeros(hour_sums.n_features))
        return out

    @staticmethod
    def _history(sums: Dict[datetime, tuple], hours: List[datetime], origin: datetime):
        """The past hours' sums as one HourSums, row 0 at origin."""
        with_values = [sums[h] for h in hours if sums[h][1] is not None]
        n_features = len(with_values[0][1]) if with_values else 0
        count, s1, s2 = np.zeros(len(hours)), np.zeros((len(hours), n_features)), np.zeros((len(hours), n_features))
        for i, hour in enumerate(hours):
            c, a, b = sums[hour]
            if a is not None and c:
                count[i], s1[i], s2[i] = c, a, b
        return patient_baseline.HourSums(int((hours[0] - origin) / HOUR) if hours else 0, count, s1, s2)

    def _hour_score(self, out, row: int, hour: datetime, worn: int, now: datetime,
                    windows: Optional[Dict[str, list]] = None) -> HourScore:
        final = self._final(hour, now)
        if not worn:
            return HourScore(hour, final, 0, None, {})
        probs = {label: [round(float(p), 6) for p in out.probs[label][row]] for label in out.labels}
        outputs = {}
        if "state_now" in out.labels:
            outputs["p_off"] = round(float(out.p_state("state_now", "off")[row]), 6)
            outputs["p_dyskinetic"] = round(float(out.p_state("state_now", "dyskinetic")[row]), 6)
        if "sleep_now" in out.labels:
            outputs["p_asleep"] = round(float(out.p_asleep("sleep_now")[row]), 6)
        if "tremor_now" in out.labels:
            outputs["p_any_tremor"] = round(1.0 - float(out.probs["tremor_now"][row][0]), 6)
            outputs["tremor_score"] = round(float(np.dot(out.probs["tremor_now"][row], TREMOR_SCORES)), 6)
        return HourScore(hour, final, worn, probs, outputs, windows)


def _windows_by_hour(out, pid: str, origin: datetime, hours: List[datetime]) -> Dict[datetime, Dict[str, list]]:
    """Each asked-for hour's worn windows, from the model's window outputs: start (seconds into the
    hour), P(OFF) and P(dyskinetic) if awake (their states' sums, as the hour's p_off), P(asleep),
    P(any tremor) and the expected tremor (0 to 2, as the hour's tremor_score). Empty for a model
    without window outputs."""
    scored = (out.windows or {}).get(pid)
    if scored is None or not len(scored.time_s):
        return {}
    probs = scored.probs
    # By the state output's own size: 3 classes, or 7 for v1 (targets.state_group).
    state = probs.get("state_now")
    p_off = state[:, list(state_group("off", state.shape[1]))].sum(axis=1) if state is not None else None
    p_dys = state[:, list(state_group("dyskinetic", state.shape[1]))].sum(axis=1) if state is not None else None
    p_asleep = probs["sleep_now"][:, ASLEEP] if "sleep_now" in probs else None
    tremor = probs.get("tremor_now")
    seconds = np.asarray(scored.time_s, dtype=float)
    result = {}
    for hour in hours:
        lo = (hour - origin).total_seconds()
        inside = np.flatnonzero((seconds >= lo) & (seconds < lo + 3600))
        if not len(inside):
            continue
        windows = {"t": np.round(seconds[inside] - lo, 1).tolist()}
        if p_off is not None:
            windows["p_off"] = np.round(p_off[inside], 4).tolist()
            windows["p_dyskinetic"] = np.round(p_dys[inside], 4).tolist()
        if p_asleep is not None:
            windows["p_asleep"] = np.round(p_asleep[inside], 4).tolist()
        if tremor is not None:
            windows["p_any_tremor"] = np.round(1.0 - tremor[inside, 0], 4).tolist()
            windows["tremor"] = np.round(tremor[inside] @ np.asarray(TREMOR_SCORES, dtype=float), 4).tolist()
        result[hour] = windows
    return result
