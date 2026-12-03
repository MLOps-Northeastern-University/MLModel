"""What the model predicts: asleep or awake, the waking state and tremor, now and in the next hour.

Owner: P2.

Each target is defined once here, so a definition (such as what counts as OFF)
changes in one place. See MODEL.md, Decisions: Outputs, and How OFF is defined.

    sleep    asleep or awake: 2 classes (the diary's "Sleep" against any kinesia answer)
    state    the waking state, from the diary's kinesia score: 3 classes, OFF (-3 to -1, akinesia),
             ON (0) and dyskinetic (+1 to +3); no label in sleep hours
    tremor   the diary's tremor score 0 to 2: 3 classes; no label in sleep hours

Each is predicted as one softmax. Sleep is its own output rather than an eighth state class: as a
state class it swallowed OFF (a still OFF hour and a sleeping hour look alike), and on its own OFF
within patients went from 0.35 to 0.75 AUC in the prototype's cross-validation (MODEL.md, Decisions: Outputs).
The rest is worked out from the class probabilities:

    P(asleep)        the sleep output's "asleep" class
    P(off)           the state output's "off" class (STATE_GROUPS), if awake
    expected score   sum of score x probability, using STATE_SCORES (-1, 0, +1) or TREMOR_SCORES
    P(any tremor)    P(1) + P(2)

A label is a target at a horizon: state_now is this hour's state, state_next_hour
the next hour's. Metric names use it: val/state_now/off_auc.

Labels are floats: the class index, or NaN where there's no answer ("No Data",
unanswered, the state or tremor in a sleep hour, or no next hour in the table). NaN rows
are left out of training and scoring, never counted as 0.
"""

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np
import pandas as pd

from model_pipeline.core.errors import ConfigError, SchemaError

# Sleep classes. Index 1 = asleep.
SLEEP_CLASSES = ("awake", "asleep")
AWAKE, ASLEEP = 0, 1

# The diary's kinesia scores, -3 (severe akinesia) to +3 (severe dyskinesia).
KINESIA_SCORES = (-3, -2, -1, 0, 1, 2, 3)
# Waking-state classes: the kinesia score's sign. Index = sign + 1. The model predicts the broad
# state, not how severe it is (MODEL.md, Decisions: Outputs). The scores keep the order for the
# expected score and the transformer's distance term: OFF and dyskinetic are furthest apart.
STATE_CLASSES = ("off", "on", "dyskinetic")
STATE_SCORES = (-1, 0, 1)
# The broad waking states, as the state classes whose probabilities add up to them.
STATE_GROUPS = {"off": (0,), "on": (1,), "dyskinetic": (2,)}
# Models trained before the 3-class change (v1) give a probability per kinesia score: their classes
# and groups, so the engine can still serve them until a 3-class model replaces them.
SEVEN_CLASS_STATE_CLASSES = (
    "severe_akinesia", "discomforting_akinesia", "slight_akinesia", "good_kinesia",
    "slight_dyskinesia", "discomforting_dyskinesia", "severe_dyskinesia")
SEVEN_CLASS_STATE_GROUPS = {"off": (0, 1, 2), "on": (3,), "dyskinetic": (4, 5, 6)}

# Tremor classes. Index = score.
TREMOR_CLASSES = ("none", "weak_or_slight", "strong_or_severe")
TREMOR_SCORES = (0, 1, 2)

# How many hours ahead each horizon's label is.
HORIZONS = {"now": 0, "next_hour": 1}

# Columns of the data pipeline's hourly table.
KINESIA_TEXT = "kinesia_text"
KINESIA_SCORE = "kinesia_score"
TREMOR_SCORE = "tremor_score"
PARTICIPANT = "participant_id"
HOUR_INDEX = "hour_index"   # hours since the participant's first diary day began
SLEEP = "Sleep"             # the diary's kinesia answer for a sleep hour


@dataclass(frozen=True)
class Target:
    """One thing the model predicts.

    Attributes:
        name: Used in label names, configs and outputs.
        classes: The class names; a label is the index of one of them.
        scores: The diary score of each class, in class order; None for a class with
            no score (both sleep classes). Used for the expected score.
        source_columns: The hourly table's columns the label is read from.
        derive: Turns the table into class indices (NaN for no label).
    """

    name: str
    classes: Tuple[str, ...]
    scores: Tuple[Optional[int], ...]
    source_columns: Tuple[str, ...]
    derive: Callable[[pd.DataFrame], pd.Series]

    def __post_init__(self):
        if len(self.scores) != len(self.classes):
            raise ConfigError(f"target {self.name!r}: one score per class needed")

    def labels(self, table):
        """This target's label for every row of the table, for the hour itself.

        Raises:
            SchemaError: A source column is missing, or a score isn't valid.
        """
        _require(table, self.source_columns, f"target {self.name!r}")
        return self.derive(table).astype(float).rename(self.name)


def _require(table, columns, needed_by):
    missing = [c for c in columns if c not in table.columns]
    if missing:
        raise SchemaError(f"{needed_by} needs column(s) {missing}")


def _read_scores(table, column, allowed):
    """The column as numbers, checking every score is one of allowed (NaN is fine)."""
    try:
        score = pd.to_numeric(table[column])
    except (ValueError, TypeError):
        raise SchemaError(f"{column} has a value that isn't a number") from None
    bad = score.notna() & ~score.isin(allowed)
    if bad.any():
        raise SchemaError(f"{column} must be a whole number from {allowed[0]} to {allowed[-1]}, "
                          f"not {score[bad].iloc[0]}")
    return score


def _sleep(table):
    # Asleep where the diary says "Sleep", awake where it gives a kinesia score, else no label.
    score = _read_scores(table, KINESIA_SCORE, KINESIA_SCORES)
    asleep = table[KINESIA_TEXT] == SLEEP
    return pd.Series(float("nan"), index=table.index).mask(score.notna(), AWAKE).mask(asleep, ASLEEP)


def _state(table):
    score = _read_scores(table, KINESIA_SCORE, KINESIA_SCORES)
    # score -3..-1 -> 0 (OFF), 0 -> 1 (ON), +1..+3 -> 2 (dyskinetic); a sleep hour has no waking state.
    return (np.sign(score) + 1).mask(table[KINESIA_TEXT] == SLEEP)


def _tremor(table):
    score = _read_scores(table, TREMOR_SCORE, TREMOR_SCORES)
    # Not labelled in sleep hours: tremor while asleep is trivially none.
    return score.mask(table[KINESIA_TEXT] == SLEEP)


TARGETS = {
    "sleep": Target("sleep", SLEEP_CLASSES, (None, None), (KINESIA_TEXT, KINESIA_SCORE), _sleep),
    "state": Target("state", STATE_CLASSES, STATE_SCORES, (KINESIA_TEXT, KINESIA_SCORE), _state),
    "tremor": Target("tremor", TREMOR_CLASSES, TREMOR_SCORES, (KINESIA_TEXT, TREMOR_SCORE), _tremor),
}


def state_group(group, n_classes):
    """The state output's classes that make up a broad state, for a model with n_classes of them:
    3 now, or 7 for a model trained before the 3-class change (v1), still served until replaced.

    Raises:
        ConfigError: Not a state group, or a state output of another size.
    """
    groups = {len(STATE_CLASSES): STATE_GROUPS, len(KINESIA_SCORES): SEVEN_CLASS_STATE_GROUPS}.get(n_classes)
    if groups is None or group not in groups:
        raise ConfigError(f"no state group {group!r} for a state output of {n_classes} classes")
    return groups[group]


def classes_and_scores(target, n_classes):
    """A target's class names and scores for an output of n_classes: the target's own, or for the
    state the 7 kinesia scores of a model from before the 3-class change. None for any other size."""
    t = get_target(target)
    if n_classes == len(t.classes):
        return t.classes, t.scores
    if target == "state" and n_classes == len(SEVEN_CLASS_STATE_CLASSES):
        return SEVEN_CLASS_STATE_CLASSES, KINESIA_SCORES
    return None


def label_name(target, horizon):
    """The name of a target at a horizon, such as state_now."""
    return f"{target}_{horizon}"


# Every label the pipeline can train, score and log metrics for.
LABEL_NAMES = frozenset(label_name(t, h) for t in TARGETS for h in HORIZONS)


def parse_label(label):
    """Split a label into its target and horizon: "state_next_hour" -> ("state", "next_hour").

    Raises:
        ConfigError: Not a known label.
    """
    for target in TARGETS:
        horizon = label[len(target) + 1:] if isinstance(label, str) and label.startswith(target + "_") else None
        if horizon in HORIZONS:
            return target, horizon
    raise ConfigError(f"unknown label {label!r}; known: {sorted(LABEL_NAMES)}")


def get_target(name):
    """Return the Target called name.

    Raises:
        ConfigError: No target has that name.
    """
    if name not in TARGETS:
        raise ConfigError(f"unknown target {name!r}; known: {sorted(TARGETS)}")
    return TARGETS[name]


def at_horizon(table, y, horizon):
    """Give each row the label from `horizon` hours later, for the same participant.

    Args:
        table: The table y was derived from, with participant_id and hour_index.
        y: Labels for the hour itself, on the table's index.
        horizon: A key of HORIZONS.

    Returns:
        pd.Series on the table's index. NaN where that later hour isn't in the
        table, so a gap or the end of a recording never borrows another hour's label.

    Raises:
        ConfigError: Unknown horizon.
        SchemaError: The columns are missing, or a participant has an hour twice.
    """
    if horizon not in HORIZONS:
        raise ConfigError(f"unknown horizon {horizon!r}; known: {sorted(HORIZONS)}")
    hours = HORIZONS[horizon]
    if hours == 0:
        return y
    _require(table, (PARTICIPANT, HOUR_INDEX), f"horizon {horizon!r}")

    # Every label, looked up by (participant, hour).
    by_hour = pd.Series(y.to_numpy(), index=pd.MultiIndex.from_arrays([table[PARTICIPANT], table[HOUR_INDEX]]))
    if by_hour.index.duplicated().any():
        raise SchemaError(f"a participant has the same {HOUR_INDEX} twice")
    # For each row, fetch (same participant, hour + hours); missing ones become NaN.
    later = by_hour.reindex(pd.MultiIndex.from_arrays([table[PARTICIPANT], table[HOUR_INDEX] + hours]))
    return pd.Series(later.to_numpy(), index=table.index, dtype=float)


def build_labels(table, targets, horizons=tuple(HORIZONS)):
    """One label column per target and horizon, such as state_now and state_next_hour.

    Args:
        table: The data pipeline's hourly table.
        targets: Target names, such as ["sleep", "state", "tremor"].
        horizons: Keys of HORIZONS. Defaults to all of them.

    Returns:
        pd.DataFrame on the table's index, columns in the order target, then horizon.

    Raises:
        ConfigError: No targets or horizons, or an unknown one.
    """
    if not targets or not horizons:
        raise ConfigError("name at least one target and one horizon")
    columns = {}
    for name in targets:
        y = get_target(name).labels(table)
        for horizon in horizons:
            columns[label_name(name, horizon)] = at_horizon(table, y, horizon)
    return pd.DataFrame(columns, index=table.index)
