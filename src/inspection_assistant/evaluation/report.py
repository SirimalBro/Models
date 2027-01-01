"""Write results as JSON for machines and Markdown for people."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from .data import VisionConfig, json_sha256
from .errors import EvaluationError
from .gate import PASS


def _plain(result: dict) -> dict:
    return {**result, "estimates": {k: asdict(v) for k, v in result["estimates"].items()}}


def to_json(header: dict, classes: dict) -> dict:
    return {
        **header,
        "classes": {
            str(class_id): {
                **{k: v for k, v in entry.items() if k not in ("overall", "areas", "reference")},
                "overall": _plain(entry["overall"]),
                "areas": {area: _plain(r) for area, r in entry["areas"].items()},
                **({"reference": _plain(entry["reference"])} if "reference" in entry else {}),
            }
            for class_id, entry in classes.items()
        },
    }


def _show(estimate, digits=2) -> str:
    if estimate.value is None:
        return "n/a"
    mark = "\\*" if estimate.no_spread else ""
    return (
        f"{estimate.value:.{digits}f} ({estimate.low:.{digits}f} to {estimate.high:.{digits}f}; "
        f"bound {estimate.bound:.{digits}f}){mark}"
    )


def _optional(value) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _cell(text) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def to_markdown(title: str, header: dict, classes: dict) -> str:
    lines = [f"# {title}", ""]
    lines += [f"- {key.replace('_', ' ')}: {value}" for key, value in header.items()]
    gated = any("verdict" in entry for entry in classes.values())
    if gated:
        lines += ["", "## Verdicts", "", "| Class | Tier | Verdict | Why |", "|---|---|---|---|"]
        for class_id, entry in classes.items():
            why = _cell("; ".join(entry["reasons"]) or "every target and bound met")
            lines.append(
                f"| {class_id} {_cell(entry['name'])} | {_cell(entry['tier'])} "
                f"| {entry['verdict']} | {why} |"
            )
    lines += [
        "",
        "## Results by class and area",
        "",
        "Each figure shows the 95% interval and the one-sided 95% bound, by bootstrap over "
        "jobs. With few jobs these are rough. An asterisk means every resample gave the same "
        "value, so the bound shows no uncertainty although some remains.",
    ]
    columns = ["recall", "precision", "f1", "photo_recall", "photo_precision", "photo_f1",
               "job_recall", "false_per_100_photos", "false_per_inspection"]
    for class_id, entry in classes.items():
        lines += ["", f"### {class_id} {_cell(entry['name'])}", ""]
        views = [("All areas", entry["overall"]), *entry["areas"].items()]
        lines.append("| Measure | " + " | ".join(_cell(name) for name, _ in views) + " |")
        lines.append("|---" * (len(views) + 1) + "|")
        rows = [("boxes", lambda r: r["instances"]), ("jobs with class", lambda r: r["jobs_with_class"]),
                ("jobs", lambda r: r["jobs"]),
                ("jobs used for false rates", lambda r: r["false_rate_jobs"])]
        rows += [(c.replace("_", " "), lambda r, c=c: _show(r["estimates"][c])) for c in columns]
        rows += [(c.replace("_", " "), lambda r, c=c: _optional(r[c]))
                 for c in ("ap50", "calibration_error", "unfamiliar_rate")]
        for name, read in rows:
            lines.append(f"| {name} | " + " | ".join(str(read(r)) for _, r in views) + " |")
        if "reference" in entry:
            flag = " **Over tolerance.**" if entry.get("recall_drop_exceeded") else ""
            lines += ["", f"Recall drop from the reference: {_optional(entry['recall_drop'])}.{flag}"]
    return "\n".join(lines) + "\n"


def proposal(report: dict, config: VisionConfig, config_sha256: str, verdicts: dict) -> dict:
    """A request to change enabled flags. Nothing in this package applies it."""
    changes = [
        {"path": f"classes.{class_id}.enabled", "from": config.classes[class_id].enabled,
         "to": verdict == PASS, "reason": f"promotion gate: {verdict}"}
        for class_id, verdict in verdicts.items()
        if config.classes[class_id].enabled != (verdict == PASS)
    ]
    return {
        "file": "vision_config.yaml",
        "status": "pending_admin_approval",
        "base_config_sha256": config_sha256,
        "gate_report_sha256": json_sha256(report),
        "artefact_sha256": report["artefact_sha256"],
        "changes": changes,
        "approved_by": None,
        "approved_at": None,
    }


def make_folder(path: Path) -> None:
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise EvaluationError(f"Cannot create {path}: {error.strerror}") from error


def write(path: Path, content) -> None:
    text = content if isinstance(content, str) else json.dumps(content, indent=2) + "\n"
    make_folder(path.parent)
    path.write_text(text, encoding="utf-8")
