import csv
import shutil

import pytest

from inspection_assistant.catalogue import DATA, CatalogueError, load


@pytest.fixture
def folder(tmp_path):
    for name in ("defects.yaml", "checklist_map.csv"):
        shutil.copy(DATA / name, tmp_path)
    return tmp_path


def change(folder, item_id, **values):
    path = folder / "checklist_map.csv"
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    next(r for r in rows if r["item_id"] == item_id).update(values)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, rows[0])
        writer.writeheader()
        writer.writerows(rows)


def approve(folder):
    path = folder / "defects.yaml"
    text = path.read_text().replace("approved_by: null", "approved_by: A Person")
    path.write_text(text.replace("approved_on: null", "approved_on: 2027-01-01"))


def test_shipped_catalogue_is_consistent():
    data = load()
    assert len(data.defects) == 107
    assert len(data.items) == 508


def test_nothing_is_mapped_until_a_person_has_checked_it(folder):
    assert load(folder).mapped_defect("weep-holes") is None
    change(folder, "weep-holes", checked_by="A Person", checked_on="2027-01-01")
    assert load(folder).mapped_defect("weep-holes") is None  # catalogue still a draft
    approve(folder)
    assert load(folder).mapped_defect("weep-holes").name == "Weep hole blocked or missing"
    assert load(folder).mapped_defect("swarf-on-roof") is None  # row not checked
    assert load(folder).mapped_defect("bedroom-2") is None


@pytest.mark.parametrize("values", [
    {"defect_ids": "D999"}, {"defect_ids": ""}, {"kind": "broad"}, {"kind": "other"},
    {"checked_by": "A Person"}])
def test_bad_rows_are_refused(folder, values):
    change(folder, "weep-holes", **values)
    with pytest.raises(CatalogueError):
        load(folder)
