"""A tiny synthetic dataset with known answers. No real photos or jobs."""

import json

import pytest
import yaml

from inspection_assistant.evaluation import cli

BOX = [0, 0, 10, 10]  # as COCO x, y, w, h and as x1, y1, x2, y2
AWAY = [50, 50, 60, 60]


class World:
    """Ten jobs of two photos. Class 1 is on the first photo of every job."""

    def __init__(self, root):
        self.root = root
        self.jobs = [f"j{i}" for i in range(10)]
        self.labels(self.jobs)
        self.config = {
            "evaluation": {"score_floor": 0.05, "match_iou": 0.3, "ap_iou": 0.5,
                           "bootstrap_resamples": 200, "bootstrap_seed": 1,
                           "calibration_bins": 10},
            "classes": {1: {"name": "test class", "threshold": 0.5, "enabled": False}},
        }
        self.targets = {
            "agreed_by": "test", "agreed_on": "2027-01-01", "min_instances": 10, "min_jobs": 8,
            "min_random_jobs": 8, "recall_drop_tolerance": 0.05,
            "classes": {1: {
                "tier": "a", "recall": {"target": 0.8, "floor": 0.6},
                "precision": {"target": 0.8, "floor": 0.6},
                "false_suggestions_per_inspection": {"target": 0.5, "ceiling": 1.0}}},
        }
        self.save()

    def path(self, name):
        return self.root / name

    def save(self):
        self.path("vision.yaml").write_text(yaml.safe_dump(self.config))
        self.path("targets.yaml").write_text(yaml.safe_dump(self.targets))

    def labels(self, jobs):
        self.jobs = list(jobs)
        images = [{"id": f"{j}-{k}", "job_id": j, "area": area}
                  for j in jobs for k, area in enumerate(["roof", "bathroom"])]
        boxes = [{"id": i, "image_id": f"{j}-0", "category_id": 1, "bbox": BOX}
                 for i, j in enumerate(jobs)]
        self.path("truth.json").write_text(
            json.dumps({"images": images, "annotations": boxes}))

    def predict(self, name, found, false=(), artefact=None, **extra):
        """found: jobs whose box is detected. false: jobs given one false suggestion."""
        row = lambda photo, job, box, score: {
            "photo_id": photo, "job_id": job, "class_id": 1, "score": score, "box": box,
            "embedding_id": "e", "model_version": name, **extra}
        rows = [row(f"{j}-0", j, BOX, 0.9) for j in found]
        rows += [row(f"{j}-1", j, AWAY, 0.8) for j in false]
        self.path(f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.path(f"{name}.meta.json").write_text(json.dumps({
            "model_version": name, "artefact_sha256": artefact or name,
            "dataset_manifest_sha256": "m", "score_floor": 0.05,
            "photo_ids": [f"{j}-{k}" for j in self.jobs for k in (0, 1)]}))

    def run(self, command, *extra):
        common = ["--ground-truth", self.path("truth.json"), "--lock", self.path("golden.lock")]
        return cli.main([str(a) for a in [command, *common, *extra]])

    def lock(self, random=None, mined=()):
        random = self.jobs if random is None else random
        return self.run("lock", "--log", self.path("runs.jsonl"), "--random", *random,
                        "--mined", *mined)

    def _scoring(self, name, reference):
        args = ["--predictions", self.path(f"{name}.jsonl"), "--config", self.path("vision.yaml"),
                "--targets", self.path("targets.yaml"), "--out", self.path("out")]
        return args + (["--reference", self.path(f"{reference}.jsonl")] if reference else [])

    def evaluate(self, name, reference=None):
        return self.run("evaluate", *self._scoring(name, reference))

    def gate(self, name, reference="fp32"):
        return self.run("gate", *self._scoring(name, reference), "--log", self.path("runs.jsonl"))

    def output(self, name="gate_report.json"):
        return json.loads(self.path("out").joinpath(name).read_text())

    def verdict(self):
        return self.output()["classes"]["1"]["verdict"]

    def runs(self):
        path = self.path("runs.jsonl")
        return path.read_text().splitlines() if path.exists() else []


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "git_state", lambda: {"git_sha": "abc", "uncommitted_changes": False})
    world = World(tmp_path)
    world.predict("fp32", found=world.jobs)
    return world
