"""Compares the new model with the one in production: acts as a release gate

Owner: Ayush

Both models' cross-validation scores are compared (release_gate in model.yaml):

- rules: what blocks a release. One rule: the rank score, the score every model is chosen and tuned
  by, must improve. It weighs the parts (OFF, dyskinetic and tremor AUC per patient, and balanced
  accuracy), so a model much better on most parts and a little worse on one still goes ahead.
  Against a model from before the rank score (v1) the rule is skipped, with a warning.
- watch: what is watched, not blocking. A part that drops by more than max_drop against the active
  model sends an alert and is tagged on the run, so the team sees it and can roll back.

A failed rule raises GateError, the run stops, and patients keep the current model. A per-patient
score the active model only has under its old _within name (v1) is read from that name.
MODEL.md, "Release gate and retraining".
"""


from model_pipeline.alerts import notify
from model_pipeline.core.errors import GateError
from model_pipeline.core.metrics import higher_is_better
from model_pipeline.utils.logging_setup import get_logger


logger = get_logger(__name__)


def passes(new, production, must_improve, higher=True):
    """Whether the new model's score passes against production's score,
    given the must_improve flag.
    If must_improve is True, the new model must strictly improve over production.
    If must_improve is False, the new model can be equal to production.
    higher=False for a score where lower is better (an error): then improving means going down."""
    if not higher:
        new, production = -new, -production
    if must_improve:
        return new > production
    return new >= production


def _score(metrics, name):
    """The metric's value, or None when it's absent or empty (NaN). A *_per_patient score falls back to
    its old *_within name, as models from before the rename (v1) logged it."""
    value = metrics.get(name)
    if value is None and name.endswith("_per_patient"):
        value = metrics.get(name[:-len("_per_patient")] + "_within")
    if value is None or value != value:
        return None
    return value


def drops(watch, new_metrics, production_metrics):
    """The watched scores that fell by more than their max_drop against the active model, as messages.
    A score either model lacks isn't compared."""
    out = []
    for item in watch:
        name = item["metric"]
        new, production = _score(new_metrics, name), _score(production_metrics, name)
        if new is None or production is None:
            continue
        fall = (production - new) if higher_is_better(name) else (new - production)
        if fall > item["max_drop"]:
            out.append(f"{name}: {new:.3f} vs {production:.3f} (down {fall:.3f}, more than {item['max_drop']})")
    return out


def failed_rules(rules, new_metrics, production_metrics):
    """The rules the new model fails, as readable messages.

    A metric neither model has (such as dyskinetic_auc when the data has no
    dyskinetic hours) can't be compared, so its rule is skipped with a warning.
    A metric only the new model lacks fails its rule.
    """
    failures = []
    for rule in rules:
        name = rule["metric"]
        new, production = _score(new_metrics, name), _score(production_metrics, name)
        if new is None and production is None:
            logger.warning("Release gate: %s is missing in both models, so it's skipped", name)
            continue
        if new is None:
            failures.append(f"{name}: missing")
            continue
        if production is None:
            logger.warning("Release gate: the active model has no %s, so it's skipped", name)
            continue
        if not passes(new, production, rule["must_improve"], higher_is_better(name)):
            failures.append(f"{name}: {new:.3f} vs {production:.3f}")
    return failures


class CompareProduction:
    """The release gate: the new model against the active one."""

    def __init__(self, cfg, tracker):
        self.rules = cfg["release_gate"]["rules"]
        self.watch = cfg["release_gate"].get("watch") or []
        self.cfg = cfg
        self.tracker = tracker

    def run(self, new_metrics, production_metrics, new_split=None, production_split=None):
        """Raise GateError unless the new model passes every rule.

        new_split, production_split: the patient splits each was cross-validated on (split_hash). When
        both are known and differ, the scores came from different patients: the gate still compares
        them, and says so in a warning and the release_gate_split tag, so a release isn't blocked by a
        new split but nobody reads the comparison as like for like.
        """
        with self.tracker.run("compare_production", tags={"owner": "P4"}):
            if production_metrics is None:
                self.tracker.set_tags({"release_gate": "first_model"})
                logger.info("No model in production yet, so the new one goes ahead")
                return
            if new_split and production_split and new_split != production_split:
                self.tracker.set_tags({"release_gate_split": "differs"})
                logger.warning("Release gate: the new model was scored on patient split %s, the active one on %s, "
                               "so their scores come from different patients", new_split, production_split,
                               extra={"event": "release_gate_split_differs"})
            failures = failed_rules(self.rules, new_metrics, production_metrics)
            self.tracker.set_tags({"release_gate": "failed" if failures else "passed"})
            if failures:
                raise GateError("production", "; ".join(failures))
            logger.info("The new model passes all %d rules", len(self.rules))
            fallen = drops(self.watch, new_metrics, production_metrics)
            if fallen:
                self.tracker.set_tags({"release_gate_drops": "; ".join(fallen)})
                notify("[Model pipeline] Released with a drop in one output",
                       "The new model passes the release gate (its rank score is higher), but these parts "
                       "fell against the active model:\n" + "\n".join(fallen)
                       + "\nRoll back with the Deploy workflow (rollback) if that output matters more.", self.cfg)
