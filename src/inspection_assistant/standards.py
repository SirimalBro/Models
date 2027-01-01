"""Which edition applies to a job, and when a tolerance may be compared.

Every answer that is not certain says so. Nothing here guesses a date, an edition or a
figure, and no clause text is stored.
"""

from __future__ import annotations

import calendar
import csv
import math
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import yaml

DATA = Path(__file__).resolve().parents[2] / "standards" / "data"
STATES = {"ACT", "NSW", "NT", "QLD", "SA", "TAS", "VIC", "WA"}
STATUSES = {"open", "licensed", "permission_pending", "pointer_only"}
COMPARATORS = {
    "max": lambda measured, limit: measured <= limit,
    "min": lambda measured, limit: measured >= limit,
}

EDITION, EITHER, NOT_HELD, UNKNOWN = "edition", "either", "not_held", "unknown"


class StandardsError(Exception):
    pass


@dataclass(frozen=True)
class JobDates:
    contract_date: date | None = None
    work_start_date: date | None = None
    approval_date: date | None = None
    completion_date: date | None = None


# Each basis returns the deciding date and the name to show when it is missing.
BASES = {
    "approval_date": lambda d: (d.approval_date, "building approval date"),
    "contract_or_work_start": lambda d: (
        d.contract_date or d.work_start_date, "contract date or work start date"
    ),
}


@dataclass(frozen=True)
class Period:
    edition: str
    jurisdiction: str
    effective_from: date | None
    effective_to: date | None
    transition_until: date | None
    verified: bool

    def covers(self, day: date) -> bool:
        return (self.effective_from or date.min) <= day <= (self.effective_to or date.max)


@dataclass(frozen=True)
class Source:
    id: str
    title: str
    status: str
    display_text: bool
    attribution: str | None
    basis: str | None
    periods: tuple[Period, ...]


@dataclass(frozen=True)
class Applicable:
    status: str
    editions: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class Tolerance:
    defect_id: str
    measure: str
    unit: str
    comparator: str
    value: float
    source_id: str
    edition: str
    item_ref: str
    jurisdiction: str
    applies_to: str
    applies_within_months: int
    measurement_method: str


@dataclass(frozen=True)
class Measurement:
    measure: str
    value: float
    unit: str
    method: str
    taken_on: date


@dataclass(frozen=True)
class Comparison:
    result: str | None  # "within", "outside" or None
    reason: str


def _day(value, where: str) -> date | None:
    if value is not None and type(value) is not date:
        raise StandardsError(f"{where}: {value!r} is not a date (YYYY-MM-DD)")
    return value


def _period(row: dict, where: str) -> Period:
    if row["jurisdiction"] not in STATES:
        raise StandardsError(f"{where}: unknown state {row['jurisdiction']!r}")
    if bool(row["verified_by"]) != bool(row["verified_on"]):
        raise StandardsError(f"{where}: a check needs both a name and a date")
    start, end, transition = (
        _day(row[key], where) for key in ("effective_from", "effective_to", "transition_until")
    )
    if row["verified_by"] and start is None:
        # A blank start would mean "always", and give very old jobs this edition.
        raise StandardsError(f"{where}: a verified row needs effective_from")
    if start and end and end < start:
        raise StandardsError(f"{where}: ends before it starts")
    if transition and (not start or transition < start):
        raise StandardsError(f"{where}: transition_until must follow effective_from")
    return Period(
        str(row["edition"]), row["jurisdiction"], start, end, transition, bool(row["verified_by"])
    )


def load_sources(path: Path = DATA / "sources.yaml") -> dict[str, Source]:
    sources: dict[str, Source] = {}
    for raw in yaml.safe_load(path.read_text(encoding="utf-8"))["sources"]:
        where = raw["id"]
        if where in sources:
            raise StandardsError(f"{where} is listed twice")
        if raw["status"] not in STATUSES:
            raise StandardsError(f"{where}: unknown status {raw['status']!r}")
        if raw["display_text"] and (raw["status"] not in ("open", "licensed")
                                    or not raw["attribution"]):
            raise StandardsError(f"{where}: text needs an open or licensed source with attribution")
        if raw["applies"] and raw["basis"] not in BASES:
            raise StandardsError(f"{where}: unknown basis {raw['basis']!r}")
        periods = [_period(row, f"{where} {row['edition']}") for row in raw["applies"]]
        periods.sort(key=lambda p: (p.jurisdiction, p.effective_from or date.min))
        for a, b in zip(periods, periods[1:]):
            if a.jurisdiction == b.jurisdiction and (
                (a.effective_to or date.max) >= (b.effective_from or date.min)
            ):
                raise StandardsError(
                    f"{where}: {a.edition} and {b.edition} overlap. Use transition_until."
                )
        sources[where] = Source(
            where, raw["title"], raw["status"], raw["display_text"], raw["attribution"],
            raw["basis"], tuple(periods),
        )
    return sources


def applicable_edition(source: Source, jurisdiction: str | None, dates: JobDates) -> Applicable:
    def unknown(reason):
        return Applicable(UNKNOWN, (), reason)

    if not jurisdiction:
        return unknown("the job has no state")
    periods = [p for p in source.periods if p.jurisdiction == jurisdiction]
    if not periods:
        return unknown(f"no edition dates are held for {jurisdiction}")
    if not all(p.verified for p in periods):
        return unknown(f"the edition dates for {jurisdiction} have not been verified")
    day, needed = BASES[source.basis](dates)
    if day is None:
        return unknown(f"the job has no {needed}")
    if day < (periods[0].effective_from or date.min):
        return Applicable(NOT_HELD, (), f"{needed} {day} is earlier than every edition held")
    for index, period in enumerate(periods):
        if not period.covers(day):
            continue
        if period.transition_until and day <= period.transition_until:
            previous = periods[index - 1] if index else None
            if previous is None or previous.effective_to != period.effective_from - timedelta(1):
                return unknown("in a transition period, but the previous edition is not held")
            return Applicable(
                EITHER, (previous.edition, period.edition),
                f"{needed} {day} is in the transition to {period.edition}",
            )
        return Applicable(EDITION, (period.edition,), f"decided by {needed} {day}")
    return unknown(f"no edition held covers {needed} {day}")


def load_tolerances(
    sources: dict[str, Source], defect_ids: set[str], path: Path = DATA / "tolerances.csv"
) -> list[Tolerance]:
    """Verified rows only. An unverified row is skipped, never used."""
    rows = []
    with path.open(encoding="utf-8", newline="") as file:
        for number, row in enumerate(csv.DictReader(file), 2):
            if row["verified"] != "yes":
                continue
            where = f"{path.name} line {number}"
            empty = [key for key, value in row.items() if not value]
            if empty:
                raise StandardsError(f"{where}: verified, but {', '.join(empty)} is empty")
            if row["defect_id"] not in defect_ids:
                raise StandardsError(f"{where}: unknown defect {row['defect_id']}")
            if row["comparator"] not in COMPARATORS:
                raise StandardsError(f"{where}: comparator must be one of {sorted(COMPARATORS)}")
            source = sources.get(row["source_id"])
            if source is None or source.status == "pointer_only":
                raise StandardsError(f"{where}: {row['source_id']} cannot supply a figure")
            if (row["edition"], row["jurisdiction"]) not in {
                (p.edition, p.jurisdiction) for p in source.periods
            }:
                raise StandardsError(f"{where}: edition and state are not in sources.yaml")
            try:
                value, months = float(row["value"]), int(row["applies_within_months"])
                date.fromisoformat(row["verified_date"])
            except ValueError as error:
                raise StandardsError(f"{where}: {error}") from error
            if not math.isfinite(value) or months < 1:
                raise StandardsError(f"{where}: value or applies_within_months is not usable")
            fields = {key: row[key] for key in Tolerance.__dataclass_fields__}
            rows.append(Tolerance(**fields | {"value": value, "applies_within_months": months}))
    return rows


def add_months(day: date, months: int) -> date:
    year, month = divmod(day.year * 12 + day.month - 1 + months, 12)
    return date(year, month + 1, min(day.day, calendar.monthrange(year, month + 1)[1]))


def compare(
    tolerance: Tolerance, measurement: Measurement, source: Source,
    jurisdiction: str | None, dates: JobDates,
) -> Comparison:
    """Compare only when the edition, the time limit, the unit and the method all fit."""
    if tolerance.source_id != source.id:
        raise StandardsError(f"{tolerance.source_id} figure checked against {source.id}")
    applies = applicable_edition(source, jurisdiction, dates)
    if applies.status != EDITION:
        return Comparison(None, applies.reason)
    if (tolerance.edition, tolerance.jurisdiction) != (applies.editions[0], jurisdiction):
        return Comparison(None, f"the {applies.editions[0]} edition applies to this job")
    if dates.completion_date is None:
        return Comparison(None, "the job has no completion date")
    last = add_months(dates.completion_date, tolerance.applies_within_months)
    if not dates.completion_date <= measurement.taken_on <= last:
        return Comparison(None, f"measured outside {dates.completion_date} to {last}")
    if measurement.measure != tolerance.measure:
        return Comparison(None, f"the figure is for {tolerance.measure}")
    if measurement.unit != tolerance.unit:
        return Comparison(None, f"measured in {measurement.unit}, stated in {tolerance.unit}")
    if measurement.method != tolerance.measurement_method:
        return Comparison(None, f"not measured by the stated method: {tolerance.measurement_method}")
    if not math.isfinite(measurement.value):
        return Comparison(None, "the measurement is not a number")
    inside = COMPARATORS[tolerance.comparator](measurement.value, tolerance.value)
    return Comparison("within" if inside else "outside", applies.reason)
