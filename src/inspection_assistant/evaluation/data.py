"""Load and check every input. Nothing here fills in a missing value."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import yaml

from .errors import EvaluationError, GoldenSetError

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels


def file_sha256(path: Path) -> str:
    return hashlib.sha256(_read(path).encode()).hexdigest()


def json_sha256(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _read(path: Path) -> str:
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError as error:
        raise EvaluationError(f"Cannot read {path}: {error.strerror}") from error


def _json(path: Path):
    try:
        return json.loads(_read(path))
    except ValueError as error:
        raise EvaluationError(f"{path} is not valid JSON: {error}") from error


def _yaml(path: Path) -> dict:
    try:
        value = yaml.safe_load(_read(path))
    except yaml.YAMLError as error:
        raise EvaluationError(f"{path} is not valid YAML: {error}") from error
    if not isinstance(value, dict):
        raise EvaluationError(f"{path} must hold a mapping")
    return value


def _need(mapping, key: str, where: str):
    if not isinstance(mapping, dict) or mapping.get(key) is None:
        raise EvaluationError(f"{where}: '{key}' is missing. A person must set it.")
    return mapping[key]


def _number(mapping, key: str, where: str, low=0.0, high=math.inf) -> float:
    value = _need(mapping, key, where)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvaluationError(f"{where}: '{key}' must be a number, got {value!r}")
    if not (math.isfinite(value) and low <= value <= high):
        raise EvaluationError(f"{where}: '{key}' = {value} is outside {low} to {high}")
    return value


def _count(mapping, key: str, where: str, low: int = 1) -> int:
    value = _number(mapping, key, where, low)
    if value != int(value):
        raise EvaluationError(f"{where}: '{key}' must be a whole number")
    return int(value)


# --- configuration -----------------------------------------------------------


@dataclass(frozen=True)
class ClassConfig:
    name: str
    threshold: float
    enabled: bool


@dataclass(frozen=True)
class VisionConfig:
    score_floor: float
    match_iou: float
    ap_iou: float
    resamples: int
    seed: int
    calibration_bins: int
    classes: dict[int, ClassConfig]


def load_vision_config(path: Path) -> VisionConfig:
    raw = _yaml(path)
    settings = _need(raw, "evaluation", str(path))
    where = f"{path} evaluation"
    floor = _number(settings, "score_floor", where, 0, 1)
    classes = {}
    for class_id, entry in (raw.get("classes") or {}).items():
        at = f"{path} class {class_id}"
        if not isinstance(class_id, int):
            raise EvaluationError(f"{at}: class ids must be whole numbers")
        enabled = _need(entry, "enabled", at)
        if not isinstance(enabled, bool):
            raise EvaluationError(f"{at}: 'enabled' must be true or false")
        classes[class_id] = ClassConfig(
            name=str(_need(entry, "name", at)),
            threshold=_number(entry, "threshold", at, floor, 1),
            enabled=enabled,
        )
    if not classes:
        raise EvaluationError(f"{path}: no classes are configured")
    return VisionConfig(
        score_floor=floor,
        match_iou=_number(settings, "match_iou", where, 0.01, 1),
        ap_iou=_number(settings, "ap_iou", where, 0.01, 1),
        resamples=_count(settings, "bootstrap_resamples", where),
        seed=_count(settings, "bootstrap_seed", where, 0),
        calibration_bins=_count(settings, "calibration_bins", where),
        classes=classes,
    )


@dataclass(frozen=True)
class Limit:
    """An observed target, and the limit its one-sided 95% bound must respect."""

    target: float
    bound: float


@dataclass(frozen=True)
class ClassTargets:
    tier: str
    recall: Limit
    precision: Limit
    false_suggestions: Limit
    job_recall: Limit | None


@dataclass(frozen=True)
class Targets:
    min_instances: int
    min_jobs: int
    min_random_jobs: int
    recall_drop_tolerance: float
    classes: dict[int, ClassTargets]


def load_targets(path: Path) -> Targets:
    raw = _yaml(path)
    where = str(path)
    _need(raw, "agreed_by", where)
    _need(raw, "agreed_on", where)

    def share(entry, key, at):
        part, at = _need(entry, key, at), f"{at} {key}"
        target = _number(part, "target", at, 0, 1)
        return Limit(target, _number(part, "floor", at, 0, target))

    classes = {}
    for class_id, entry in (raw.get("classes") or {}).items():
        at = f"{path} class {class_id}"
        rate = _need(entry, "false_suggestions_per_inspection", at)
        rate_at = f"{at} false_suggestions_per_inspection"
        target = _number(rate, "target", rate_at)
        classes[class_id] = ClassTargets(
            tier=str(_need(entry, "tier", at)),
            recall=share(entry, "recall", at),
            precision=share(entry, "precision", at),
            false_suggestions=Limit(target, _number(rate, "ceiling", rate_at, target)),
            job_recall=share(entry, "job_recall", at) if "job_recall" in entry else None,
        )
    if not classes:
        raise EvaluationError(f"{path}: no class has targets")
    return Targets(
        min_instances=_count(raw, "min_instances", where),
        min_jobs=_count(raw, "min_jobs", where),
        min_random_jobs=_count(raw, "min_random_jobs", where),
        recall_drop_tolerance=_number(raw, "recall_drop_tolerance", where, 0, 1),
        classes=classes,
    )


# --- ground truth ------------------------------------------------------------


@dataclass(frozen=True)
class Photo:
    photo_id: str
    job_id: str
    area: str


@dataclass(frozen=True)
class GroundTruth:
    photos: dict[str, Photo]
    boxes: dict[tuple[str, int], list[Box]]  # (photo id, class id) -> boxes
    sha256: str

    @property
    def jobs(self) -> set[str]:
        return {photo.job_id for photo in self.photos.values()}


def load_ground_truth(path: Path) -> GroundTruth:
    """COCO file whose images also carry 'job_id' and 'area'."""
    raw = _json(path)
    photos: dict[str, Photo] = {}
    for image in _need(raw, "images", str(path)):
        at = f"{path} image {image.get('id')}"
        photo_id = str(_need(image, "id", at))
        if photo_id in photos:
            raise EvaluationError(f"{at}: duplicate image id")
        photos[photo_id] = Photo(
            photo_id, str(_need(image, "job_id", at)), str(_need(image, "area", at))
        )
    if not photos:
        raise EvaluationError(f"{path}: no images")
    boxes = defaultdict(list)
    for item in _need(raw, "annotations", str(path)):
        at = f"{path} annotation {item.get('id')}"
        photo_id = str(_need(item, "image_id", at))
        if photo_id not in photos:
            raise EvaluationError(f"{at}: unknown image {photo_id}")
        if item.get("iscrowd"):
            raise EvaluationError(f"{at}: crowd boxes are not supported")
        x, y, w, h = _box(_need(item, "bbox", at), at)
        if w <= 0 or h <= 0:
            raise EvaluationError(f"{at}: box has no area")
        boxes[photo_id, int(_need(item, "category_id", at))].append((x, y, x + w, y + h))
    return GroundTruth(photos, dict(boxes), file_sha256(path))


def _box(value, where: str) -> Box:
    ok = isinstance(value, list) and len(value) == 4
    if not ok or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in value):
        raise EvaluationError(f"{where}: box must be four numbers")
    return tuple(float(v) for v in value)


# --- predictions -------------------------------------------------------------


@dataclass(frozen=True)
class Detection:
    score: float
    box: Box
    confidence: float  # what the inspector sees: calibrated if supplied, else score
    unfamiliar: bool | None


@dataclass(frozen=True)
class Predictions:
    model_version: str
    artefact_sha256: str
    dataset_manifest_sha256: str
    detections: dict[tuple[str, int], list[Detection]]  # best score first
    sha256: str


def load_predictions(path: Path, truth: GroundTruth, config: VisionConfig) -> Predictions:
    """Read predictions.jsonl and the run manifest beside it (<name>.meta.json).

    The manifest lists the photos the artefact processed. Without it, a photo that
    was skipped looks the same as a photo with nothing found, which would hide
    false suggestions.
    """
    path = Path(path)
    meta_path = path.with_suffix(".meta.json")
    meta = _json(meta_path)
    at = str(meta_path)
    version = str(_need(meta, "model_version", at))
    if _number(meta, "score_floor", at, 0, 1) > config.score_floor:
        raise EvaluationError(f"{at}: detections were cut above the configured score floor")
    processed = {str(p) for p in _need(meta, "photo_ids", at)}
    if processed != set(truth.photos):
        raise EvaluationError(
            f"{at}: photos do not match the ground truth "
            f"({len(set(truth.photos) - processed)} not processed, "
            f"{len(processed - set(truth.photos))} unknown)"
        )

    detections = defaultdict(list)
    for number, line in enumerate(_read(path).splitlines(), 1):
        if not line.strip():
            continue
        at = f"{path} line {number}"
        try:
            row = json.loads(line)
        except ValueError as error:
            raise EvaluationError(f"{at}: not valid JSON") from error
        photo = truth.photos.get(str(_need(row, "photo_id", at)))
        if photo is None:
            raise EvaluationError(f"{at}: unknown photo")
        if str(_need(row, "job_id", at)) != photo.job_id:
            raise EvaluationError(f"{at}: job id differs from the ground truth")
        if str(_need(row, "model_version", at)) != version:
            raise EvaluationError(f"{at}: model version differs from the manifest")
        box = _box(_need(row, "box", at), at)
        if box[2] <= box[0] or box[3] <= box[1]:
            raise EvaluationError(f"{at}: box must be x1, y1, x2, y2 with a positive area")
        score = _number(row, "score", at, 0, 1)
        confidence = score
        if row.get("confidence") is not None:
            confidence = _number(row, "confidence", at, 0, 1)
        class_id = _need(row, "class_id", at)
        if class_id not in config.classes:
            raise EvaluationError(f"{at}: class {class_id} is not in the vision config")
        if score >= config.score_floor:
            detections[photo.photo_id, class_id].append(
                Detection(score, box, confidence, row.get("unfamiliar"))
            )
    for found in detections.values():
        found.sort(key=lambda d: (-d.score, d.box))
    return Predictions(
        model_version=version,
        artefact_sha256=str(_need(meta, "artefact_sha256", str(meta_path))),
        dataset_manifest_sha256=str(_need(meta, "dataset_manifest_sha256", str(meta_path))),
        detections=dict(detections),
        sha256=file_sha256(path),
    )


# --- golden lock -------------------------------------------------------------


@dataclass(frozen=True)
class GoldenLock:
    version: int
    jobs: dict[str, str]  # job id -> "random" or "mined"
    ground_truth_sha256: str
    content_sha256: str

    @property
    def random_jobs(self) -> set[str]:
        return {job for job, draw in self.jobs.items() if draw == "random"}


def _lock_hash(jobs: dict[str, str], truth_sha256: str) -> str:
    return json_sha256({"jobs": jobs, "ground_truth_sha256": truth_sha256})


def build_lock(version: int, draws: dict[str, str], truth: GroundTruth) -> dict:
    jobs = {str(job): draw for job, draw in draws.items()}
    if set(jobs) != truth.jobs:
        raise GoldenSetError("The job list and the ground truth hold different jobs")
    if not set(jobs.values()) <= {"random", "mined"}:
        raise GoldenSetError("Each job must be marked 'random' or 'mined'")
    return {
        "version": version,
        "jobs": dict(sorted(jobs.items())),
        "ground_truth_sha256": truth.sha256,
        "content_sha256": _lock_hash(jobs, truth.sha256),
    }


def load_lock(path: Path) -> GoldenLock:
    raw = _json(path)
    at = str(path)
    lock = GoldenLock(
        version=_count(raw, "version", at),
        jobs=_need(raw, "jobs", at),
        ground_truth_sha256=_need(raw, "ground_truth_sha256", at),
        content_sha256=_need(raw, "content_sha256", at),
    )
    if lock.content_sha256 != _lock_hash(lock.jobs, lock.ground_truth_sha256):
        raise GoldenSetError(f"{path} was edited by hand. Rebuild it with a new version.")
    return lock


def check_lock(lock: GoldenLock, truth: GroundTruth) -> None:
    if lock.ground_truth_sha256 != truth.sha256 or set(lock.jobs) != truth.jobs:
        raise GoldenSetError(
            "The golden labels differ from the lock. Rebuild the lock with a new version."
        )
