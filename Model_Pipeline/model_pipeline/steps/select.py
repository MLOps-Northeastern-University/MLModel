"""Picks the model to release, after validation and bias.

Owner: Ayush

Keeps only the candidates that passed the validation and bias gates and that the inference
engine can run (models/registry.ENGINE_NEEDS), then picks the one with the best selection
metric. The model runs on the server (MODEL.md, "On the phone"), so the phone isn't a limit.
When export.device.required is true, a candidate must also be exportable to the
phone. Raises GateError when no candidate is left.
"""

import math

from model_pipeline.core.errors import GateError
from model_pipeline.core.metrics import higher_is_better
from model_pipeline.models.registry import servable
from model_pipeline.utils.logging_setup import get_logger

logger = get_logger(__name__)


def eligible(candidates, need_device=False):
    """The candidates that passed the gates and that the engine can serve, and, with need_device,
    that can run on the phone too. A candidate of a family the engine can't serve (it needs events
    or patients) is left out, so it can't win and then be refused at release."""
    kept = []
    for c in candidates:
        if not c.get("gates_passed", False) or (need_device and not c.get("exportable", False)):
            continue
        if c.get("family") and not servable(c["family"]):
            logger.info("%s left out: the engine can't serve a %s model", c.get("name"), c["family"],
                        extra={"event": "not_servable", "candidate": c.get("name")})
            continue
        kept.append(c)
    return kept


def best(candidates, metric):
    """The candidate with the best score on metric: the highest, or the lowest for an error
    (core/metrics.higher_is_better). If two candidates tie, the first one in the list is kept. A
    candidate without the score (it couldn't be computed, so it was left out) is skipped, with a log
    line. Raises GateError if no candidate is eligible, or none has the score."""

    if not candidates:
        raise GateError("selection", "no eligible candidates found")
    scored = []
    for c in candidates:
        value = c.get("metrics", {}).get(metric)
        if isinstance(value, (int, float)) and math.isfinite(value):
            scored.append(c)
        else:
            logger.warning("%s left out: it has no %s", c.get("name"), metric,
                           extra={"event": "no_selection_metric", "candidate": c.get("name"), "metric": metric})
    if not scored:
        raise GateError("selection", f"no eligible candidate has {metric}")

    pick = max if higher_is_better(metric) else min
    return pick(scored, key=lambda c: c["metrics"][metric])


class SelectModel:
    """Picks the best eligible candidate and records the choice."""

    def __init__(self, cfg, tracker):
        self.metric = cfg["selection"]["metric"]
        self.need_device = cfg["export"]["device"]["required"]
        self.tracker = tracker

    def run(self, candidates):
        """The chosen candidate. Raises GateError when none is eligible."""
        with self.tracker.run("select_model", tags={"owner": "P4"}):
            kept = eligible(candidates, self.need_device)
            chosen = best(kept, self.metric)
            self.tracker.set_tags({"selected_model": chosen["name"]})
            logger.info("Selected %s: %s %.3f, from %d of %d candidates", chosen["name"],
                        self.metric, chosen["metrics"][self.metric], len(kept), len(candidates))
            return chosen
