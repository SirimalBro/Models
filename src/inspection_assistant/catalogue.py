"""The defect catalogue and the map from checklist items to defects."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import yaml

DATA = Path(__file__).resolve().parents[2] / "catalogue" / "data"
PHOTO = {"good", "limited", "geometry", "check"}
# How many defects an item of each kind may point to.
KINDS = {
    "one": lambda n: n == 1,  # goes straight to its defect once checked
    "choose": lambda n: n > 1,  # the inspector picks from a short list
    "broad": lambda n: n == 0,  # a room or trade: match the inspector's own words
    "progress": lambda n: n == 0,  # records progress, not a defect
}


class CatalogueError(Exception):
    pass


@dataclass(frozen=True)
class Defect:
    id: str
    area: str
    name: str
    photo: str


@dataclass(frozen=True)
class ChecklistItem:
    id: str
    text: str
    kind: str
    defect_ids: tuple[str, ...]
    checked: bool


@dataclass(frozen=True)
class Catalogue:
    approved: bool
    defects: dict[str, Defect]
    items: dict[str, ChecklistItem]

    def mapped_defect(self, item_id: str) -> Defect | None:
        """The one defect a checked item points to. Unchecked rows are never used."""
        item = self.items.get(item_id)
        if not self.approved or item is None or item.kind != "one" or not item.checked:
            return None
        return self.defects[item.defect_ids[0]]


def load(folder: Path = DATA) -> Catalogue:
    raw = yaml.safe_load((folder / "defects.yaml").read_text(encoding="utf-8"))
    defects: dict[str, Defect] = {}
    for entry in raw["defects"]:
        defect = Defect(**entry)
        if defect.id in defects:
            raise CatalogueError(f"{defect.id} is used twice")
        if defect.photo not in PHOTO:
            raise CatalogueError(f"{defect.id}: unknown photo value {defect.photo!r}")
        defects[defect.id] = defect

    items: dict[str, ChecklistItem] = {}
    with (folder / "checklist_map.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            ids = tuple(row["defect_ids"].split())
            item_id = row["item_id"]
            if item_id in items:
                raise CatalogueError(f"{item_id} is listed twice")
            if row["kind"] not in KINDS or not KINDS[row["kind"]](len(ids)):
                raise CatalogueError(f"{item_id}: kind {row['kind']!r} with {len(ids)} defects")
            if unknown := set(ids) - set(defects):
                raise CatalogueError(f"{item_id}: unknown defects {sorted(unknown)}")
            if bool(row["checked_by"]) != bool(row["checked_on"]):
                raise CatalogueError(f"{item_id}: a check needs both a name and a date")
            items[item_id] = ChecklistItem(
                item_id, row["item_text"], row["kind"], ids, bool(row["checked_by"])
            )
    approved = bool(raw["approved_by"] and raw["approved_on"])
    return Catalogue(approved, defects, items)
