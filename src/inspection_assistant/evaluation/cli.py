"""inspection-eval: lock | evaluate | gate"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from . import data, report
from .errors import EvaluationError, GoldenSetError
from .gate import ROUNDING, GoldenLog, judge, recall_drop
from .metrics import score_class


def git_state() -> dict:
    def run(*args):
        done = subprocess.run(["git", *args], capture_output=True, text=True)
        if done.returncode:
            raise EvaluationError("Run this inside the git repository, after a first commit")
        return done.stdout.strip()

    return {"git_sha": run("rev-parse", "HEAD"), "uncommitted_changes": bool(run("status", "--porcelain"))}


def _header(predictions, truth, args) -> dict:
    return {
        "model_version": predictions.model_version,
        "artefact_sha256": predictions.artefact_sha256,
        "dataset_manifest_sha256": predictions.dataset_manifest_sha256,
        "ground_truth_sha256": truth.sha256,
        "predictions_sha256": predictions.sha256,
        "vision_config_sha256": data.file_sha256(args.config),
        **git_state(),
    }


def _score(class_ids, truth, predictions, reference, config, random_jobs=None) -> dict:
    areas = sorted({photo.area for photo in truth.photos.values()})
    results = {}
    for class_id in class_ids:
        entry = {
            "name": config.classes[class_id].name,
            "threshold": config.classes[class_id].threshold,
            "overall": score_class(class_id, truth, predictions, config, random_jobs),
            "areas": {
                area: score_class(class_id, truth, predictions, config, random_jobs, area)
                for area in areas
            },
        }
        if reference:
            entry["reference"] = score_class(class_id, truth, reference, config, random_jobs)
            entry["recall_drop"] = recall_drop(entry["overall"], entry["reference"])
        results[class_id] = entry
    return results


def cmd_lock(args) -> None:
    truth = data.load_ground_truth(args.ground_truth)
    log = GoldenLog(args.log)
    newest = max((run["lock_version"] for run in log.runs), default=0)
    if args.lock.exists():
        newest = max(newest, data.load_lock(args.lock).version)
    draws = {job: "random" for job in args.random} | {job: "mined" for job in args.mined}
    if set(args.random) & set(args.mined):
        raise GoldenSetError("A job cannot be both random and mined")
    report.write(args.lock, data.build_lock(newest + 1, draws, truth))
    print(f"Locked {len(draws)} golden jobs as version {newest + 1}: {args.lock}")


def cmd_evaluate(args) -> None:
    config = data.load_vision_config(args.config)
    truth = data.load_ground_truth(args.ground_truth)
    if args.lock.exists():
        golden = truth.jobs & set(data.load_lock(args.lock).jobs)
        if golden:
            raise GoldenSetError(
                f"{len(golden)} golden jobs are in this data. Only 'gate' may score them."
            )
    else:
        print(f"Warning: {args.lock} not found, so golden jobs cannot be checked", file=sys.stderr)
    predictions = data.load_predictions(args.predictions, truth, config)
    reference = args.reference and data.load_predictions(args.reference, truth, config)
    header = _header(predictions, truth, args)
    classes = _score(sorted(config.classes), truth, predictions, reference, config)
    if reference:
        header["reference_sha256"] = reference.artefact_sha256
        tolerance = data.load_targets(args.targets).recall_drop_tolerance
        for entry in classes.values():
            drop = entry["recall_drop"]
            entry["recall_drop_exceeded"] = drop is not None and drop > tolerance + ROUNDING
    report.write(args.out / "evaluation.json", report.to_json(header, classes))
    report.write(args.out / "evaluation.md", report.to_markdown("Evaluation", header, classes))
    print(f"Wrote {args.out / 'evaluation.md'}")


def cmd_gate(args) -> None:
    config = data.load_vision_config(args.config)
    targets = data.load_targets(args.targets)
    class_ids = args.classes or sorted(targets.classes)
    unknown = [c for c in class_ids if c not in targets.classes or c not in config.classes]
    if unknown:
        raise EvaluationError(f"Classes without targets or without config: {unknown}")
    truth = data.load_ground_truth(args.ground_truth)
    lock = data.load_lock(args.lock)
    data.check_lock(lock, truth)
    predictions = data.load_predictions(args.predictions, truth, config)
    reference = data.load_predictions(args.reference, truth, config)
    header = _header(predictions, truth, args) | {
        "reference_sha256": reference.artefact_sha256,
        "targets_sha256": data.file_sha256(args.targets),
        "golden_lock_version": lock.version,
        "golden_lock_sha256": lock.content_sha256,
    }
    log = GoldenLog(args.log)
    log.check(lock, predictions.artefact_sha256, class_ids)

    classes = _score(class_ids, truth, predictions, reference, config, lock.random_jobs)
    verdicts = {}
    for class_id, entry in classes.items():
        limits = targets.classes[class_id]
        verdict, reasons = judge(entry["overall"], entry["reference"], limits, targets)
        entry |= {"tier": limits.tier, "verdict": verdict, "reasons": reasons}
        drop = entry["recall_drop"]
        entry["recall_drop_exceeded"] = (
            drop is not None and drop > targets.recall_drop_tolerance + ROUNDING
        )
        verdicts[class_id] = verdict

    # A golden run must not be used up by a folder that cannot be written to.
    report.make_folder(args.out)
    # Logged before anyone can read a result, so no golden run goes unrecorded.
    log.append(lock, predictions, reference, verdicts)
    full = report.to_json(header, classes)
    report.write(args.out / "gate_report.json", full)
    report.write(args.out / "gate_report.md", report.to_markdown("Gate report", header, classes))
    report.write(
        args.out / "config_proposal.json",
        report.proposal(full, config, header["vision_config_sha256"], verdicts),
    )
    for class_id, verdict in verdicts.items():
        print(f"{class_id} {config.classes[class_id].name}: {verdict}")
    print(f"Wrote {args.out / 'gate_report.md'}. Commit {args.log}.")


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog="inspection-eval", description=__doc__)
    commands = top.add_subparsers(required=True)

    def add(name, function, help_text):
        sub = commands.add_parser(name, help=help_text)
        sub.set_defaults(function=function)
        sub.add_argument("--ground-truth", type=Path, required=True)
        sub.add_argument("--lock", type=Path, default=Path("splits/golden_jobs.lock"))
        return sub

    def scoring(sub, reference_required):
        sub.add_argument("--predictions", type=Path, required=True)
        sub.add_argument("--reference", type=Path, required=reference_required,
                         help="predictions to compare with, normally fp32")
        sub.add_argument("--config", type=Path, default=Path("config/vision_config.yaml"))
        sub.add_argument("--targets", type=Path, default=Path("config/targets.yaml"))
        sub.add_argument("--out", type=Path, required=True)

    log = {"type": Path, "default": Path("splits/golden_runs.jsonl")}
    lock = add("lock", cmd_lock, "fix the golden jobs and their labels")
    lock.add_argument("--random", nargs="*", default=[], help="job ids drawn at random")
    lock.add_argument("--mined", nargs="*", default=[], help="job ids chosen for their defects")
    lock.add_argument("--log", **log)
    scoring(add("evaluate", cmd_evaluate, "score validation or shadow data"), False)
    gate = add("gate", cmd_gate, "score golden jobs once and judge each class")
    scoring(gate, True)
    gate.add_argument("--classes", type=int, nargs="+", help="default: every class with targets")
    gate.add_argument("--log", **log)
    return top


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    try:
        args.function(args)
    except EvaluationError as error:
        print(f"Refused: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
