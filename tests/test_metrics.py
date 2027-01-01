import pytest

from inspection_assistant.evaluation import data
from inspection_assistant.evaluation.data import Detection
from inspection_assistant.evaluation.metrics import (
    average_precision, calibration_error, iou, match, percentile, score_class)


def det(box, score=0.9):
    return Detection(score, box, score, None)


def score(world, name, **options):
    config = data.load_vision_config(world.path("vision.yaml"))
    truth = data.load_ground_truth(world.path("truth.json"))
    return score_class(1, truth, data.load_predictions(world.path(f"{name}.jsonl"), truth, config),
                       config, **options)


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)
    assert iou((0, 0, 10, 10), (10, 0, 20, 10)) == 0


def test_match_at_the_limit():
    half = [(0, 0, 10, 10)]
    assert match([det((0, 0, 10, 3))], half, 0.3) == [True]
    assert match([det((0, 0, 10, 2.9))], half, 0.3) == [False]


def test_second_detection_of_one_box_is_false():
    box = (0, 0, 10, 10)
    assert match([det(box), det(box)], [box], 0.3) == [True, False]
    assert match([det(box), det(box)], [box, box], 0.3) == [True, True]


def test_known_rates(world):
    # 8 of 10 boxes found, 2 false suggestions, 20 photos, 10 jobs.
    world.predict("m", found=world.jobs[:8], false=world.jobs[:2])
    result = score(world, "m")
    values = {name: e.value for name, e in result["estimates"].items()}
    assert values == pytest.approx({
        "recall": 0.8, "precision": 0.8, "f1": 0.8, "photo_recall": 0.8,
        "photo_precision": 0.8, "photo_f1": 0.8, "job_recall": 0.8,
        "false_per_100_photos": 10, "false_per_inspection": 0.2})
    assert (result["instances"], result["jobs_with_class"], result["jobs"]) == (10, 10, 10)
    assert result["ap50"] == pytest.approx(0.8)


def test_area_view_holds_only_that_area(world):
    world.predict("m", found=world.jobs, false=world.jobs[:5])
    roof, bathroom = (score(world, "m", area=a)["estimates"] for a in ("roof", "bathroom"))
    assert roof["precision"].value == 1
    assert bathroom["precision"].value == 0
    assert bathroom["recall"].value is None


def test_false_rate_uses_random_jobs_only(world):
    world.predict("m", found=world.jobs, false=["j0", "j1"])
    rate = lambda jobs: score(world, "m", random_jobs=jobs)["estimates"]["false_per_inspection"]
    assert rate({"j0", "j1", "j2", "j3"}).value == 0.5
    assert rate({"j5", "j6"}).value == 0


def test_bootstrap_resamples_jobs_and_repeats_exactly(world):
    world.config["evaluation"]["bootstrap_resamples"] = 4000
    world.save()
    world.predict("m", found=world.jobs[:8])
    first = score(world, "m")["estimates"]["recall"]
    assert first == score(world, "m")["estimates"]["recall"]
    # Ten equal jobs, so recall is binomial(10, 0.8) / 10: 5th centile 0.6, 2.5th 0.5, 97.5th 1.0.
    assert (first.bound, first.low, first.high) == pytest.approx((0.6, 0.5, 1.0))


def test_bootstrap_does_not_split_a_job(world):
    """All boxes in one job: every resample that holds it gives the same recall."""
    import json
    raw = json.loads(world.path("truth.json").read_text())
    raw["annotations"] = [{"id": i, "image_id": "j0-0", "category_id": 1,
                           "bbox": [20 * i, 0, 10, 10]} for i in range(10)]
    world.path("truth.json").write_text(json.dumps(raw))
    world.predict("m", found=["j0"])
    recall = score(world, "m")["estimates"]["recall"]
    assert (recall.value, recall.low, recall.high) == pytest.approx((0.1, 0.1, 0.1))
    assert recall.no_spread


def test_false_rate_bound_is_the_upper_one(world):
    world.predict("m", found=[], false=world.jobs[:5])
    estimates = score(world, "m")["estimates"]
    assert estimates["false_per_inspection"].bound > 0.5
    assert estimates["precision"].value == 0


def test_average_precision():
    assert average_precision([(0.9, True), (0.8, False), (0.7, True)], 2) == pytest.approx(5 / 6)
    assert average_precision([], 2) == 0
    assert average_precision([(0.9, False)], 0) is None


def test_calibration_error():
    assert calibration_error([(0.75, True)] * 3 + [(0.75, False)], 10) == pytest.approx(0)
    assert calibration_error([(1.0, False)], 10) == 1
    assert calibration_error([], 10) is None


def test_percentile():
    assert percentile([0, 1, 2, 3, 4], 50) == 2
    assert percentile([0, 10], 95) == pytest.approx(9.5)
