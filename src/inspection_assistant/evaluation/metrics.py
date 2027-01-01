"""Box matching, per-job counts, and intervals by bootstrap over jobs."""

from __future__ import annotations

import random
from dataclasses import dataclass, fields
from functools import lru_cache

from .data import Box, Detection, GroundTruth, Predictions, VisionConfig


def iou(a: Box, b: Box) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    overlap = width * height
    area = lambda box: (box[2] - box[0]) * (box[3] - box[1])
    return overlap / (area(a) + area(b) - overlap)


def match(detections: list[Detection], boxes: list[Box], min_iou: float) -> list[bool]:
    """Say which detections are correct. Detections come best score first.

    Each takes the free labelled box it overlaps most, and a labelled box is used
    once, so a second detection of the same defect is a false suggestion.
    """
    free = list(boxes)
    correct = []
    for detection in detections:
        best = max(free, key=lambda box: iou(detection.box, box), default=None)
        hit = best is not None and iou(detection.box, best) >= min_iou
        if hit:
            free.remove(best)
        correct.append(hit)
    return correct


@dataclass
class JobCounts:
    """Counts for one class in one job."""

    photos: int = 0
    boxes: int = 0
    found: int = 0
    false: int = 0
    photos_present: int = 0
    photos_found: int = 0
    photos_false: int = 0
    present: int = 0
    flagged: int = 0


@dataclass(frozen=True)
class Estimate:
    value: float | None
    low: float | None = None  # two-sided 95% interval
    high: float | None = None
    bound: float | None = None  # one-sided 95% bound on the unfavourable side
    no_spread: bool = False  # every resample agreed, so the bound shows no uncertainty


def _ratio(top: float, bottom: float) -> float | None:
    return top / bottom if bottom else None


# Each rate reads counts summed over jobs (c) and the number of jobs (n).
RATES = {
    "recall": lambda c, n: _ratio(c["found"], c["boxes"]),
    "precision": lambda c, n: _ratio(c["found"], c["found"] + c["false"]),
    "f1": lambda c, n: _ratio(2 * c["found"], c["found"] + c["false"] + c["boxes"]),
    "photo_recall": lambda c, n: _ratio(c["photos_found"], c["photos_present"]),
    "photo_precision": lambda c, n: _ratio(
        c["photos_found"], c["photos_found"] + c["photos_false"]
    ),
    "photo_f1": lambda c, n: _ratio(
        2 * c["photos_found"], c["photos_found"] + c["photos_false"] + c["photos_present"]
    ),
    "job_recall": lambda c, n: _ratio(c["flagged"], c["present"]),
}
FALSE_RATES = {
    "false_per_100_photos": lambda c, n: _ratio(100 * c["false"], c["photos"]),
    "false_per_inspection": lambda c, n: _ratio(c["false"], n),
}


@lru_cache(maxsize=64)
def _draws(jobs: int, resamples: int, seed: int) -> tuple[tuple[int, ...], ...]:
    source = random.Random(seed)
    return tuple(tuple(source.choices(range(jobs), k=jobs)) for _ in range(resamples))


def percentile(ordered: list[float], percent: float) -> float:
    """Linear interpolation between the two nearest ranks."""
    position = (len(ordered) - 1) * percent / 100
    below = int(position)
    above = min(below + 1, len(ordered) - 1)
    return ordered[below] + (ordered[above] - ordered[below]) * (position - below)


def _estimates(rows: list[JobCounts], rates: dict, config: VisionConfig, worst_high: bool):
    """Resample whole jobs, because photos from one house are not independent."""
    n = len(rows)
    if not n:
        return {name: Estimate(None) for name in rates}
    draws = _draws(n, config.resamples, config.seed)
    observed, columns = {}, {}
    for field in fields(JobCounts):
        values = [getattr(row, field.name) for row in rows]
        observed[field.name] = sum(values)
        columns[field.name] = [sum(map(values.__getitem__, draw)) for draw in draws]
    resampled = [dict(zip(columns, sums)) for sums in zip(*columns.values())]
    result = {}
    for name, rate in rates.items():
        value = rate(observed, n)
        samples = sorted(v for v in (rate(counts, n) for counts in resampled) if v is not None)
        if value is None or not samples:
            result[name] = Estimate(None)
            continue
        result[name] = Estimate(
            value,
            percentile(samples, 2.5),
            percentile(samples, 97.5),
            percentile(samples, 95 if worst_high else 5),
            samples[0] == samples[-1],
        )
    return result


def average_precision(scored: list[tuple[float, bool]], boxes: int) -> float | None:
    """Area under the precision envelope (every recall step, not COCO's 101 points)."""
    if not boxes:
        return None
    hits = [hit for _, hit in sorted(scored, key=lambda item: -item[0])]
    found, precisions = 0, []
    for rank, hit in enumerate(hits, 1):
        found += hit
        precisions.append(found / rank)
    total = best = 0.0
    for hit, precision in zip(reversed(hits), reversed(precisions)):
        best = max(best, precision)
        total += best * hit
    return total / boxes


def calibration_error(shown: list[tuple[float, bool]], bins: int) -> float | None:
    if not shown:
        return None
    gaps = [0.0] * bins
    for confidence, hit in shown:
        gaps[min(int(confidence * bins), bins - 1)] += confidence - hit
    return sum(map(abs, gaps)) / len(shown)


def score_class(
    class_id: int,
    truth: GroundTruth,
    predictions: Predictions,
    config: VisionConfig,
    random_jobs: set[str] | None = None,
    area: str | None = None,
) -> dict:
    """Score one class at its configured threshold, over all areas or within one.

    random_jobs limits the false-suggestion rates to jobs drawn at random. Mined jobs
    were chosen because they hold defects, so their rate says little about real work.
    """
    threshold = config.classes[class_id].threshold
    jobs: dict[str, JobCounts] = {}
    ranked, shown, unfamiliar = [], [], []
    for photo in truth.photos.values():
        if area is not None and photo.area != area:
            continue
        row = jobs.setdefault(photo.job_id, JobCounts())
        boxes = truth.boxes.get((photo.photo_id, class_id), [])
        raw = predictions.detections.get((photo.photo_id, class_id), [])
        kept = [d for d in raw if d.score >= threshold]
        correct = match(kept, boxes, config.match_iou)

        row.photos += 1
        row.boxes += len(boxes)
        row.found += sum(correct)
        row.false += len(kept) - sum(correct)
        row.photos_present += bool(boxes)
        row.photos_found += bool(boxes and kept)
        row.photos_false += bool(kept and not boxes)
        row.present |= bool(boxes)
        row.flagged |= any(correct)

        ranked += zip([d.score for d in raw], match(raw, boxes, config.ap_iou))
        shown += zip([d.confidence for d in kept], correct)
        unfamiliar += [d.unfamiliar for d in kept if d.unfamiliar is not None]

    order = sorted(jobs)
    rows = [jobs[job] for job in order]
    drawn = [jobs[job] for job in order if random_jobs is None or job in random_jobs]
    instances = sum(row.boxes for row in rows)
    return {
        "instances": instances,
        "jobs_with_class": sum(row.present for row in rows),
        "jobs": len(rows),
        "false_rate_jobs": len(drawn),
        "estimates": {
            **_estimates(rows, RATES, config, worst_high=False),
            **_estimates(drawn, FALSE_RATES, config, worst_high=True),
        },
        "ap50": average_precision(ranked, instances),
        "calibration_error": calibration_error(shown, config.calibration_bins),
        "unfamiliar_rate": sum(unfamiliar) / len(unfamiliar) if unfamiliar else None,
    }
