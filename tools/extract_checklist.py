"""Read the checklist items out of the office report templates.

    python tools/extract_checklist.py <folder of .dotm files> > items.json

Writes one row per distinct item, with the templates it appears in. Takes headings only.
It never copies report text, names or contact details, and it does not run macros.
"""

import json
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
# Stage and handover templates: numbered bold lines are items, other bold lines headings.
# Pre-purchase and dilapidation templates have no items. Their headings name places, and
# the inspector writes sentences under each.
STAGE_START = "Following are observations", "SITE & FACILITIES"
STAGE_END = "IDENTIFIED DEFECTS"
PLACE_FILLS = {"FDE9D9", "FBD4B4", "FBE4D5", "C4BC96"}
PLACE_END = ("NOTES", "STRUCTURAL DEFECTS", "GLOSSARY", "CONDITIONS FOR")
# Instructions to office staff that sit inside some headings.
STAFF = re.compile(r"\s*[\[(]?\b(staff|admin|reviewer)\b.*$", re.I)


def paragraphs(path):
    root = ET.fromstring(zipfile.ZipFile(path).read("word/document.xml"))
    for p in root.iter(W + "p"):
        bold = ""
        for run in p.iter(W + "r"):
            flag = run.find(f"{W}rPr/{W}b")
            if flag is not None and flag.get(W + "val") not in ("0", "false"):
                bold += "".join(t.text or "" for t in run.iter(W + "t"))
        text = "".join(t.text or "" for t in p.iter(W + "t"))
        shade = p.find(f"{W}pPr/{W}shd")
        yield (
            re.sub(r"\s+", " ", text).strip(),
            re.sub(r"\s+", " ", bold).strip(),
            shade.get(W + "fill") if shade is not None else None,
            p.find(f"{W}pPr/{W}numPr") is not None,
        )


def clean(text):
    return STAFF.sub("", text).strip(" .:;[(")


def items(path):
    rows = list(paragraphs(path))
    staged = any(text.startswith(STAGE_END) for text, _, _, _ in rows)
    section = group = ""
    started = False
    for text, bold, fill, numbered in rows:
        if started and text.startswith(STAGE_END if staged else PLACE_END):
            # A dilapidation report can have notes between its parts.
            if staged or text.startswith(PLACE_END[1:]):
                return
            continue
        if staged and not started:
            started = text.startswith(STAGE_START)
            if not started:
                continue
        heading = clean(bold)
        if len(heading) < 3 or (len(heading.split()) > 12):
            continue
        if staged:
            if numbered:
                yield {"kind": "item", "section": section, "group": group, "text": heading}
            elif heading.isupper():
                section, group = heading, ""
            else:
                group = heading
        elif fill in PLACE_FILLS:
            section, started = heading, True
        elif started and not numbered:
            yield {"kind": "place", "section": section, "group": "", "text": heading}


def context(row):
    """Keep apart items that share a name but mean different work, such as lintels."""
    where = f"{row['section']} {row['group']}".lower()
    if "waterproofing" in where:
        return "balcony" if "balcony" in where else "wet area"
    return "frame" if "framework" in where else ""


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def report_type(path):
    name = re.sub(r"^.*?ACESPECT_", "", path.stem)
    name = re.sub(r"_(Office_Template|Nov_2026|NOV_2026).*$", "", name)
    # "<client>_-_<template>": a client's name must not reach the repository.
    return " ".join(name.split("_-_")[-1].replace("_", " ").split())


if __name__ == "__main__":
    merged = {}
    for template in sorted(Path(sys.argv[1]).glob("*.dotm")):
        for row in items(template):
            key = "/".join(filter(None, (row["kind"], slug(context(row)), slug(row["text"]))))
            entry = merged.setdefault(
                key, {"item_id": key, "text": row["text"], "context": context(row), "reports": []}
            )
            if report_type(template) not in entry["reports"]:
                entry["reports"].append(report_type(template))
    json.dump(sorted(merged.values(), key=lambda e: e["item_id"]), sys.stdout, indent=1,
              ensure_ascii=False)
