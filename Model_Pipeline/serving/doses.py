"""The doses a patient logged in the app, as the dose events a model reads: each with its LEDD.

The same table and rules as training (Data_Pipeline/config/ledd.yaml, applied by
data_pipeline/ledd.py): export ships the table in the bundle (ledd.yaml) of every model that reads
events, so a version always converts doses with the table it was trained with.

    table = LeddTable.from_dict(yaml.safe_load(...))
    events, skipped = dose_events(doses, table, origin, participant)

The portal's names are matched with the table's "mednova" names, then its drug ids. A dose of a drug the
table doesn't know, or whose amount can't be read, is left out and listed in skipped (the caller
logs it): the hour is still scored, from the doses that could be read. Drugs the table counts as
no LEDD (rule none) are left out without a word. Like training:

    dose            LEDD = mg x factor
    fixed           LEDD = factor, once per day (UTC), at the first dose that day
    levodopa_boost  no event of its own: raises the levodopa doses it covers (that whole day, or the
                    hours after it), COMT inhibitors first, then istradefylline on top of them

Every logged dose is "on_time", as every training dose was (COPS only says a dose was taken).
"""

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from model_pipeline.core.data import EVENT_COLUMNS
from model_pipeline.core.errors import SchemaError

APP = "mednova"                   # the table's names section for the care portal's drug names
WHOLE_DAY = "whole_day"
BOOST_OF = ("levodopa", "levodopa_and_comt")
RULES = ("dose", "fixed", "levodopa_boost", "none")


@dataclass(frozen=True)
class Drug:
    id: str
    rule: str
    factor: Optional[float]
    levodopa: bool = False
    boost: Union[str, float, None] = None
    of: str = "levodopa"


@dataclass(frozen=True)
class Dose:
    """One dose the patient logged as taken: when, and the prescription's name and amount."""
    taken_at: datetime
    name: str
    dose: str


def normalise_name(name) -> str:
    """As data_pipeline/ledd.py: lower-case, single spaces, no spaces around "/"."""
    name = re.sub(r"\s+", " ", str(name).strip().lower())
    return re.sub(r"\s*/\s*", "/", name)


class LeddTable:
    """The drugs and the app's names from ledd.yaml."""

    def __init__(self, drugs: Dict[str, Drug], names: Dict[str, str]):
        self.drugs, self.names = drugs, names

    @classmethod
    def from_dict(cls, raw: dict) -> "LeddTable":
        drugs = {}
        for drug_id, d in (raw.get("drugs") or {}).items():
            if d.get("rule") not in RULES:
                raise SchemaError(f"ledd.yaml: {drug_id} has rule {d.get('rule')!r}")
            drugs[drug_id] = Drug(drug_id, d["rule"], d.get("factor"), bool(d.get("levodopa")), d.get("boost"),
                                  d.get("of", "levodopa"))
        names = {}
        for name, drug_id in ((raw.get("names") or {}).get(APP) or {}).items():
            if drug_id not in drugs:
                raise SchemaError(f"ledd.yaml: app name {name!r} maps to unknown drug {drug_id!r}")
            names[normalise_name(name)] = drug_id
        return cls(drugs, names)

    def drug(self, name: str) -> Optional[Drug]:
        """The drug an app name means (its app name, or the drug id itself), or None."""
        key = normalise_name(name)
        drug_id = self.names.get(key) or (key.replace(" ", "_") if key.replace(" ", "_") in self.drugs else None)
        return self.drugs.get(drug_id) if drug_id else None


_NUMBER = r"\d+(?:[.,]\d+)?"


def parse_mg(text: str) -> Optional[float]:
    """The milligrams of the drug in a prescription's dose: "100 mg" -> 100, "1.5mg" -> 1.5. A combination
    gives its levodopa: "25/100 mg" -> 100 (carbidopa/levodopa: the larger), "25/100/200 mg" -> 100
    (carbidopa/levodopa/entacapone: the middle one). None when there's no number, or the unit isn't mg
    (a tablet count can't be converted)."""
    text = str(text).strip().lower()
    if not text:
        return None
    has_mg = re.search(r"\d\s*mg\b|\bmg\b", text)
    other_unit = re.search(r"\d\s*(?:mcg|µg|ug|g|ml)\b|\b(?:tablets?|tabs?|capsules?|caps?|puffs?)\b", text)
    if other_unit and not has_mg:
        return None
    combination = re.search(rf"{_NUMBER}(?:\s*/\s*{_NUMBER})+", text)
    if combination:
        parts = [float(x.replace(",", ".")) for x in re.findall(_NUMBER, combination.group(0))]
        return parts[1] if len(parts) == 3 else max(parts)
    single = re.search(_NUMBER, text)
    return float(single.group(0).replace(",", ".")) if single else None


def dose_events(doses: Sequence[Dose], table: LeddTable, origin: datetime,
                participant: str) -> Tuple[pd.DataFrame, List[dict]]:
    """The dose events (core/data.EVENT_COLUMNS, time_s in seconds from origin) and the doses left out:
    [{"name", "reason": "unknown_drug" | "unreadable_dose"}]."""
    rows, boosts, skipped, fixed_days = [], [], [], set()
    for d in sorted(doses, key=lambda d: d.taken_at):
        drug = table.drug(d.name)
        if drug is None:
            skipped.append({"name": d.name, "reason": "unknown_drug"})
            continue
        if drug.rule == "none":
            continue
        time_s = (d.taken_at - origin).total_seconds()
        if drug.rule == "levodopa_boost":
            boosts.append((d.taken_at, time_s, drug))
            continue
        if drug.rule == "fixed":
            day = d.taken_at.date()
            if (drug.id, day) not in fixed_days:
                fixed_days.add((drug.id, day))
                rows.append({"time_s": time_s, "day": day, "drug": drug, "base": float(drug.factor)})
            continue
        mg = parse_mg(d.dose)
        if mg is None:
            skipped.append({"name": d.name, "reason": "unreadable_dose"})
            continue
        rows.append({"time_s": time_s, "day": d.taken_at.date(), "drug": drug, "base": mg * float(drug.factor)})

    base = np.array([r["base"] for r in rows], dtype=float)
    is_levodopa = np.array([r["drug"].levodopa for r in rows], dtype=bool)
    times = np.array([r["time_s"] for r in rows], dtype=float)
    days = [r["day"] for r in rows]
    comt, extra = np.zeros(len(rows)), np.zeros(len(rows))
    for of in BOOST_OF:      # COMT boosts first: istradefylline applies on top of them
        for booster in {b[2] for b in boosts if b[2].of == of}:
            covered = np.zeros(len(rows), dtype=bool)
            for taken_at, start, drug in boosts:
                if drug is not booster:
                    continue
                if drug.boost == WHOLE_DAY:
                    covered |= np.array([day == taken_at.date() for day in days], dtype=bool)
                else:
                    covered |= (times >= start) & (times < start + float(drug.boost) * 3600)
            covered &= is_levodopa
            amount = (base if of == "levodopa" else base + comt) * float(booster.factor)
            (comt if of == "levodopa" else extra)[covered] += amount[covered]
    events = pd.DataFrame({"participant_id": [participant] * len(rows), "time_s": times, "kind": "dose",
                           "ledd": base + comt + extra, "source": "on_time", "kinesia_score": np.nan,
                           "tremor_score": np.nan}, columns=list(EVENT_COLUMNS))
    return events, skipped


def check_in_events(check_ins: Sequence[Tuple[datetime, Optional[int], Optional[int]]], origin: datetime,
                    participant: str) -> pd.DataFrame:
    """Check-ins (answered at, kinesia -3..3 or None, tremor 0..2 or None) as events, those with an answer."""
    rows = [{"participant_id": participant, "time_s": (at - origin).total_seconds(), "kind": "check_in",
             "ledd": np.nan, "source": None, "kinesia_score": kinesia, "tremor_score": tremor}
            for at, kinesia, tremor in check_ins if kinesia is not None or tremor is not None]
    return pd.DataFrame(rows, columns=list(EVENT_COLUMNS))


def within(events: pd.DataFrame, first_s: float, before_s: float = 0.0) -> pd.DataFrame:
    """The events from first_s - before_s on: an event before the first window would be put on it."""
    return events[events["time_s"] >= first_s - before_s].reset_index(drop=True)


__all__ = ["APP", "Dose", "LeddTable", "check_in_events", "dose_events", "normalise_name", "parse_mg", "within"]
