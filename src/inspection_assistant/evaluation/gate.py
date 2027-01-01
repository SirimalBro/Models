"""The per-class verdict, and the log that stops golden jobs being reused."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .data import ClassTargets, GoldenLock, Predictions, Targets
from .errors import EvaluationError, GoldenSetError

PASS, FAIL, INSUFFICIENT = "PASS", "FAIL", "INSUFFICIENT"
# Recall and its tolerance come from division, so 0.90 - 0.88 must not exceed 0.02.
ROUNDING = 1e-9


def judge(result: dict, reference: dict, limits: ClassTargets, targets: Targets):
    """Return the verdict and the reasons for it."""
    short = []
    for have, need, what in (
        (result["instances"], targets.min_instances, "golden boxes"),
        (result["jobs_with_class"], targets.min_jobs, "golden jobs with the class"),
        (result["false_rate_jobs"], targets.min_random_jobs, "randomly drawn golden jobs"),
    ):
        if have < need:
            short.append(f"{have} {what}, needs {need}")
    if short:
        return INSUFFICIENT, short

    missed, unsure = [], []
    estimates = result["estimates"]
    checks = [("recall", limits.recall), ("precision", limits.precision)]
    if limits.job_recall:
        checks.append(("job_recall", limits.job_recall))
    for name, limit in checks:
        estimate = estimates[name]
        if estimate.value is None:
            missed.append(f"{name} is undefined: nothing was suggested")
        elif estimate.value < limit.target:
            missed.append(f"{name} {estimate.value:.3f} is below target {limit.target}")
        elif estimate.bound < limit.bound:
            unsure.append(f"{name} lower bound {estimate.bound:.3f} is below floor {limit.bound}")
    false = estimates["false_per_inspection"]
    limit = limits.false_suggestions
    if false.value > limit.target:
        missed.append(f"{false.value:.2f} false suggestions per inspection, target {limit.target}")
    elif false.bound > limit.bound:
        unsure.append(
            f"false suggestions upper bound {false.bound:.2f} is above ceiling {limit.bound}"
        )
    drop = recall_drop(result, reference)
    if drop > targets.recall_drop_tolerance + ROUNDING:
        missed.append(
            f"recall fell {drop:.3f} from the reference, tolerance {targets.recall_drop_tolerance}"
        )
    if missed:
        return FAIL, missed + unsure
    return (INSUFFICIENT, unsure) if unsure else (PASS, [])


def recall_drop(result: dict, reference: dict) -> float | None:
    new, old = (r["estimates"]["recall"].value for r in (result, reference))
    return None if new is None or old is None else old - new


class GoldenLog:
    """Append-only record of golden runs, kept in git beside the lock."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.runs: list[dict] = []
        if self.path.exists():
            try:
                lines = self.path.read_text(encoding="utf-8").splitlines()
                self.runs = [json.loads(line) for line in lines if line.strip()]
            except ValueError as error:
                raise GoldenSetError(f"{path} is damaged. Restore it from git.") from error

    def check(self, lock: GoldenLock, artefact_sha256: str, class_ids: list[int]) -> None:
        """Raise unless every class may be gated on this lock with this artefact."""
        for run in self.runs:
            same_version = run["lock_version"] == lock.version
            if same_version != (run["lock_sha256"] == lock.content_sha256):
                raise GoldenSetError(
                    f"Golden lock version {lock.version} does not match the version and hash "
                    f"logged on {run['at']}. A changed lock needs a new version."
                )
        problems = []
        jobs = set(lock.jobs)
        for class_id in class_ids:
            runs = [r for r in self.runs if str(class_id) in r["verdicts"]]
            for run in runs:
                verdict = run["verdicts"][str(class_id)]
                reused = jobs & set(run["jobs"])
                if verdict == PASS or not reused:
                    continue
                if verdict == FAIL:
                    problems.append(
                        f"class {class_id} failed on {run['at']}; {len(reused)} of these jobs "
                        "were scored then. Use golden jobs it has not been scored on."
                    )
                elif run["artefact_sha256"] != artefact_sha256:
                    problems.append(
                        f"class {class_id} was INSUFFICIENT on {run['at']} with another "
                        "artefact. Gate that artefact, or use unscored golden jobs."
                    )
                elif not jobs > set(run["jobs"]):
                    problems.append(
                        f"class {class_id} was INSUFFICIENT on {run['at']}. Add golden jobs "
                        "to that set, under a new lock version."
                    )
        if problems:
            raise GoldenSetError("Golden jobs cannot be reused:\n- " + "\n- ".join(problems))

    def append(
        self, lock: GoldenLock, candidate: Predictions, reference: Predictions, verdicts: dict
    ) -> dict:
        run = {
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "lock_version": lock.version,
            "lock_sha256": lock.content_sha256,
            "jobs": sorted(lock.jobs),
            "model_version": candidate.model_version,
            "artefact_sha256": candidate.artefact_sha256,
            "reference_sha256": reference.artefact_sha256,
            "verdicts": {str(class_id): verdict for class_id, verdict in verdicts.items()},
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as log:
                log.write(json.dumps(run, sort_keys=True) + "\n")
        except OSError as error:
            raise EvaluationError(f"Cannot write {self.path}: {error.strerror}") from error
        self.runs.append(run)
        return run
