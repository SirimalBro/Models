"""Dates and figures here are made up for the tests. They are not from any standard."""

import csv
from datetime import date

import pytest
import yaml

from inspection_assistant import catalogue
from inspection_assistant.standards import (
    DATA, JobDates, Measurement, StandardsError, add_months, applicable_edition, compare,
    load_sources, load_tolerances)


def row(edition, start, end, until=None, state="VIC", verified=True):
    return {"edition": edition, "jurisdiction": state, "effective_from": start,
            "effective_to": end, "transition_until": until,
            "verified_by": "T" if verified else None,
            "verified_on": date(2027, 1, 1) if verified else None}


GUIDE = [row("2015", date(2015, 1, 1), date(2026, 7, 31)), row("2026", date(2026, 8, 1), None)]
CODE = [row("2022", date(2023, 1, 1), date(2026, 4, 30)),
        row("2025", date(2026, 5, 1), None, until=date(2026, 10, 31))]


@pytest.fixture
def load(tmp_path):
    def build(rows, basis="contract_or_work_start", **changes):
        path = tmp_path / "sources.yaml"
        entry = {"id": "s", "title": "S", "status": "permission_pending", "display_text": False,
                 "attribution": None, "basis": basis, "applies": rows} | changes
        path.write_text(yaml.safe_dump({"sources": [entry]}))
        return load_sources(path)["s"]
    return build


def answer(source, state="VIC", **dates):
    result = applicable_edition(source, state, JobDates(**dates))
    return result.status, result.editions


def test_guide_edition_turns_over_on_the_contract_date(load):
    guide = load(GUIDE)
    assert answer(guide, contract_date=date(2026, 7, 31)) == ("edition", ("2015",))
    assert answer(guide, contract_date=date(2026, 8, 1)) == ("edition", ("2026",))


def test_contract_date_outranks_work_start(load):
    guide = load(GUIDE)
    old, new = date(2026, 6, 1), date(2026, 9, 1)
    assert answer(guide, contract_date=old, work_start_date=new) == ("edition", ("2015",))
    assert answer(guide, work_start_date=new) == ("edition", ("2026",))


def test_only_the_date_named_by_the_basis_is_used(load):
    assert answer(load(GUIDE), approval_date=date(2026, 9, 1)) == ("unknown", ())
    assert answer(load(CODE, "approval_date"), contract_date=date(2026, 9, 1)) == ("unknown", ())


def test_transition_returns_either(load):
    code = load(CODE, "approval_date")
    both = ("either", ("2022", "2025"))
    assert answer(code, approval_date=date(2026, 4, 30)) == ("edition", ("2022",))
    assert answer(code, approval_date=date(2026, 5, 1)) == both
    assert answer(code, approval_date=date(2026, 10, 31)) == both
    assert answer(code, approval_date=date(2026, 11, 1)) == ("edition", ("2025",))


def test_transition_without_the_previous_edition_is_unknown(load):
    code = load(CODE[1:], "approval_date")
    assert answer(code, approval_date=date(2026, 6, 1)) == ("unknown", ())


def test_a_1995_approval_is_not_held(load):
    code = load(CODE, "approval_date")
    assert answer(code, approval_date=date(1995, 1, 1)) == ("not_held", ())


def test_missing_state_other_state_and_gaps_are_unknown(load):
    day = {"contract_date": date(2026, 9, 1)}
    assert answer(load(GUIDE), None, **day) == ("unknown", ())
    assert answer(load(GUIDE), "NSW", **day) == ("unknown", ())
    gap = [row("a", date(2015, 1, 1), date(2020, 1, 1)), row("b", date(2021, 1, 1), None)]
    assert answer(load(gap), contract_date=date(2020, 6, 1)) == ("unknown", ())


def test_one_unverified_row_makes_the_state_unknown(load):
    rows = [row("2015", date(2015, 1, 1), date(2026, 7, 31), verified=False), GUIDE[1]]
    assert answer(load(rows), contract_date=date(2026, 9, 1)) == ("unknown", ())


def test_shipped_sources_give_no_answer_until_verified():
    sources = load_sources()
    for name in ("guide", "ncc"):
        day = date(2026, 9, 1)
        result = answer(sources[name], contract_date=day, approval_date=day)
        assert result == ("unknown", ())
    assert load_tolerances(sources, set(catalogue.load().defects)) == []


@pytest.mark.parametrize("rows, changes", [
    ([GUIDE[0], row("2026", date(2026, 7, 1), None)], {}),
    ([row("x", date(2026, 8, 1), date(2026, 7, 1))], {}),
    ([row("x", None, None, state="Victoria")], {}),
    ([row("x", "1 August", None)], {}),
    ([row("x", date(2020, 1, 1), None) | {"verified_on": None}], {}),
    ([row("x", None, None)], {}),
    (GUIDE, {"basis": "completion_date"}),
    (GUIDE, {"status": "pointer_only", "display_text": True, "attribution": "x"}),
    (GUIDE, {"status": "open", "display_text": True})])
def test_bad_sources_are_refused(load, rows, changes):
    with pytest.raises(StandardsError):
        load(rows, **changes)


# --- tolerances ---

FIGURE = {"defect_id": "D1", "measure": "bow", "unit": "mm", "comparator": "max", "value": "7",
          "source_id": "s", "edition": "2026", "item_ref": "0.0", "jurisdiction": "VIC",
          "applies_to": "walls", "applies_within_months": "3", "measurement_method": "2 m edge",
          "verified": "yes", "verifier": "T", "verified_date": "2027-01-01"}
DONE = date(2026, 11, 30)
JOB = JobDates(contract_date=date(2026, 9, 1), completion_date=DONE)


@pytest.fixture
def figures(tmp_path, load):
    def read(**changes):
        path = tmp_path / "tolerances.csv"
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, FIGURE)
            writer.writeheader()
            writer.writerow(FIGURE | changes)
        return load_tolerances({"s": load(GUIDE)}, {"D1"}, path)
    return read


def check(figures, load, job=JOB, comparator="max", **changes):
    made = {"measure": "bow", "value": 7, "unit": "mm", "method": "2 m edge",
            "taken_on": date(2026, 12, 15)} | changes
    [figure] = figures(comparator=comparator)
    return compare(figure, Measurement(**made), load(GUIDE), "VIC", job).result


def test_boundary_values(figures, load):
    assert check(figures, load, value=7) == "within"
    assert check(figures, load, value=7.1) == "outside"
    assert check(figures, load, comparator="min", value=7) == "within"
    assert check(figures, load, comparator="min", value=6.9) == "outside"


@pytest.mark.parametrize("changes", [
    {"unit": "cm"}, {"method": "by eye"}, {"measure": "plumb"}, {"value": float("nan")},
    {"taken_on": date(2026, 11, 29)}, {"taken_on": date(2027, 3, 1)}])
def test_no_comparison_when_the_measurement_does_not_fit(figures, load, changes):
    assert check(figures, load, **changes) is None


def test_last_day_of_the_time_limit_counts(figures, load):
    assert add_months(DONE, 3) == date(2027, 2, 28)
    assert check(figures, load, taken_on=date(2027, 2, 28)) == "within"


@pytest.mark.parametrize("job", [
    JobDates(contract_date=date(2026, 7, 1), completion_date=DONE),
    JobDates(contract_date=date(2026, 9, 1)), JobDates(completion_date=DONE)])
def test_no_comparison_for_another_edition_or_missing_dates(figures, load, job):
    assert check(figures, load, job=job) is None


def test_unverified_figures_are_skipped(figures):
    assert figures(verified="no") == []


@pytest.mark.parametrize("changes", [
    {"verifier": ""}, {"defect_id": "D9"}, {"comparator": "<"}, {"value": "x"},
    {"edition": "2019"}, {"source_id": "other"}, {"applies_within_months": "0"}])
def test_bad_verified_figures_are_refused(figures, changes):
    with pytest.raises(StandardsError):
        figures(**changes)
