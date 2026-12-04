from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
import yaml

from serving.doses import Dose, LeddTable, check_in_events, dose_events, parse_mg, within

DAY = datetime(2026, 11, 28, 6, tzinfo=timezone.utc)
HOUR = timedelta(hours=1)
LEDD_YAML = Path(__file__).resolve().parents[3] / "Data_Pipeline" / "config" / "ledd.yaml"


@pytest.fixture(scope="module")
def table():
    return LeddTable.from_dict(yaml.safe_load(LEDD_YAML.read_text(encoding="utf-8")))


@pytest.mark.parametrize("text, mg", [("100 mg", 100), ("100mg", 100), ("1.5 mg", 1.5), ("0,5 mg", 0.5),
                                      ("25/100 mg", 100), ("50 / 200", 200), ("100", 100),
                                      ("2 tablets", None), ("200 mcg", None), ("", None), ("half", None)])
def test_the_milligrams_are_read_from_the_prescription(text, mg):
    assert parse_mg(text) == mg


def test_app_names_brands_and_drug_ids_all_find_the_drug(table):
    assert table.drug("Sinemet").id == table.drug("Carbidopa / Levodopa").id == "levodopa_ir"
    assert table.drug("  STALEVO ").id == "levodopa_carbidopa_entacapone"
    assert table.drug("levodopa_cr").id == "levodopa_cr"            # a drug id works too
    assert table.drug("Pramipexole").id == "pramipexole_salt"
    assert table.drug("vitamin d") is None


def test_each_dose_gets_its_ledd_as_training_does(table):
    doses = [Dose(DAY, "Sinemet", "25/100 mg"), Dose(DAY + HOUR, "Sinemet CR", "200 mg"),
             Dose(DAY + 2 * HOUR, "Ropinirole", "2 mg"), Dose(DAY + 3 * HOUR, "Stalevo", "100 mg")]
    events, skipped = dose_events(doses, table, DAY, "p1")
    assert skipped == []
    assert events["time_s"].tolist() == [0, 3600, 7200, 10800]
    np.testing.assert_allclose(events["ledd"], [100, 150, 40, 133])          # 100x1, 200x0.75, 2x20, 100x1.33
    assert set(events["kind"]) == {"dose"} and set(events["source"]) == {"on_time"}


def test_unknown_drugs_and_unreadable_doses_are_left_out_and_listed(table):
    doses = [Dose(DAY, "Sinemet", "100 mg"), Dose(DAY, "Mystery pill", "5 mg"), Dose(DAY, "Sinemet", "1 tablet"),
             Dose(DAY, "Benztropine", "1 mg")]                                # no LEDD: left out silently
    events, skipped = dose_events(doses, table, DAY, "p1")
    assert len(events) == 1 and events["ledd"].iloc[0] == 100
    assert skipped == [{"name": "Mystery pill", "reason": "unknown_drug"},
                       {"name": "Sinemet", "reason": "unreadable_dose"}]


def test_boosters_raise_the_levodopa_they_cover_and_fixed_drugs_count_once_a_day(table):
    doses = [Dose(DAY, "Entacapone", "200 mg"), Dose(DAY + HOUR, "Sinemet", "100 mg"),
             Dose(DAY + 5 * HOUR, "Sinemet", "100 mg"),                       # 5 h on: entacapone covers 4 h
             Dose(DAY, "Safinamide", "100 mg"), Dose(DAY + 2 * HOUR, "Safinamide", "100 mg")]
    events, _ = dose_events(doses, table, DAY, "p1")
    by_time = dict(zip(events["time_s"], events["ledd"]))
    assert by_time[3600] == pytest.approx(133)                                # 100 + 0.33 x 100
    assert by_time[5 * 3600] == pytest.approx(100)
    assert by_time[0] == 150 and 7200 not in by_time                          # safinamide: 150 once that day


def test_check_ins_become_events_and_old_events_are_cut(table):
    answers = check_in_events([(DAY, -2, 1), (DAY + HOUR, None, None), (DAY + 2 * HOUR, None, 2)], DAY, "p1")
    assert answers["kinesia_score"].tolist()[0] == -2 and len(answers) == 2   # the unanswered one is dropped
    assert within(answers, first_s=3600)["time_s"].tolist() == [7200]
    assert within(answers, first_s=3600, before_s=3600)["time_s"].tolist() == [0, 7200]


# The names Careportal's medicine list saves (src/features/patients/model/parkinsonsMedicines.ts), and its aliases.
PORTAL_MEDICINES = ["Carbidopa/levodopa", "Carbidopa/levodopa CR", "Carbidopa/levodopa ER",
                    "Carbidopa/levodopa/entacapone", "Pramipexole", "Pramipexole ER", "Ropinirole", "Ropinirole ER",
                    "Rotigotine", "Rasagiline", "Selegiline", "Safinamide", "Entacapone", "Opicapone", "Amantadine",
                    "Amantadine ER", "Istradefylline", "levodopa/carbidopa", "levodopa/carbidopa cr",
                    "levodopa/carbidopa/entacapone"]


def test_every_medicine_the_portal_offers_is_in_the_table(table):
    assert [name for name in PORTAL_MEDICINES if table.drug(name) is None] == []
    assert table.drug("Carbidopa/levodopa ER").id == "levodopa_er_capsule"


def test_a_three_part_combination_gives_its_levodopa():
    assert parse_mg("12.5/50/200 mg") == 50 and parse_mg("25/100/200 mg") == 100
