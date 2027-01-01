import json

import pytest

from inspection_assistant.evaluation import cli


def reasons(world):
    return " ".join(world.output()["classes"]["1"]["reasons"])


def test_pass_proposes_enabling_and_changes_nothing(world):
    world.lock()
    world.predict("m", found=world.jobs)
    before = world.path("vision.yaml").read_text()
    assert world.gate("m") == 0
    assert world.verdict() == "PASS"
    proposal = world.output("config_proposal.json")
    assert proposal["changes"][0] | {"reason": ""} == {
        "path": "classes.1.enabled", "from": False, "to": True, "reason": ""}
    assert proposal["status"] == "pending_admin_approval"
    assert world.path("vision.yaml").read_text() == before
    assert "| 1 test class | a | PASS |" in world.path("out/gate_report.md").read_text()


def test_report_records_its_origins(world):
    world.lock()
    world.gate("fp32")
    for key in ("git_sha", "artefact_sha256", "dataset_manifest_sha256", "vision_config_sha256",
                "targets_sha256", "golden_lock_sha256"):
        assert world.output()[key]


def test_fail_on_recall_turns_an_enabled_class_off(world):
    world.config["classes"][1]["enabled"] = True
    world.save()
    world.lock()
    world.predict("m", found=world.jobs[:7])
    world.gate("m")
    assert world.verdict() == "FAIL"
    assert "recall 0.700 is below target" in reasons(world)
    assert world.output("config_proposal.json")["changes"][0]["to"] is False


def test_fail_on_false_suggestions(world):
    world.targets["classes"][1]["precision"] = {"target": 0.1, "floor": 0.1}
    world.save()
    world.lock()
    world.predict("m", found=world.jobs, false=world.jobs[:6])
    world.gate("m")
    assert world.verdict() == "FAIL"
    assert "false suggestions per inspection" in reasons(world)


def test_fail_on_recall_drop_from_reference(world):
    world.lock()
    world.predict("m", found=world.jobs[:9])
    world.gate("m")
    assert world.verdict() == "FAIL"
    assert "recall fell 0.100" in reasons(world)


def test_recall_drop_equal_to_the_tolerance_is_allowed(world):
    world.targets["recall_drop_tolerance"] = 0.1
    world.save()
    world.lock()
    world.predict("m", found=world.jobs[:9])
    world.gate("m")
    assert world.verdict() == "PASS"


def test_fail_when_nothing_is_suggested(world):
    world.lock()
    world.predict("m", found=[])
    world.gate("m")
    assert world.verdict() == "FAIL"


@pytest.mark.parametrize("key, text", [
    ("min_instances", "golden boxes"), ("min_jobs", "golden jobs with the class"),
    ("min_random_jobs", "randomly drawn")])
def test_insufficient_when_too_few(world, key, text):
    world.targets[key] = 11
    world.save()
    world.lock()
    world.gate("fp32")
    assert world.verdict() == "INSUFFICIENT"
    assert text in reasons(world)


def test_insufficient_when_only_the_bound_misses(world):
    world.targets["classes"][1]["recall"] = {"target": 0.8, "floor": 0.79}
    world.targets["recall_drop_tolerance"] = 0.5
    world.save()
    world.lock()
    world.predict("m", found=world.jobs[:9])
    world.gate("m")
    assert world.verdict() == "INSUFFICIENT"
    assert "lower bound" in reasons(world)
    assert world.output("config_proposal.json")["changes"] == []


def test_optional_job_recall_target(world):
    world.targets["classes"][1]["job_recall"] = {"target": 0.95, "floor": 0.5}
    world.targets["recall_drop_tolerance"] = 0.5
    world.save()
    world.lock()
    world.predict("m", found=world.jobs[:9])
    world.gate("m")
    assert world.verdict() == "FAIL"
    assert "job_recall" in reasons(world)


# --- protection of the golden jobs ---


def test_refuses_labels_changed_after_the_lock(world, capsys):
    world.lock()
    raw = json.loads(world.path("truth.json").read_text())
    raw["annotations"].pop()
    world.path("truth.json").write_text(json.dumps(raw))
    assert world.gate("fp32") == 2
    assert "differ from the lock" in capsys.readouterr().err
    assert not world.runs()


def test_refuses_a_hand_edited_lock(world, capsys):
    world.lock()
    raw = json.loads(world.path("golden.lock").read_text())
    raw["jobs"]["j0"] = "mined"
    world.path("golden.lock").write_text(json.dumps(raw))
    assert world.gate("fp32") == 2
    assert "edited by hand" in capsys.readouterr().err


def test_refuses_a_changed_lock_under_the_same_version(world, capsys):
    world.lock()
    world.gate("fp32")
    world.lock(random=world.jobs[:9], mined=["j9"])
    raw = json.loads(world.path("golden.lock").read_text())
    assert raw["version"] == 2
    raw["version"] = 1
    world.path("golden.lock").write_text(json.dumps(raw))
    assert world.gate("fp32") == 2
    assert "needs a new version" in capsys.readouterr().err


def test_after_a_fail_no_artefact_may_reuse_those_jobs(world, capsys):
    world.lock()
    world.predict("bad", found=[])
    world.gate("bad")
    assert world.gate("fp32") == 2
    assert "failed on" in capsys.readouterr().err
    assert len(world.runs()) == 1

    # Mixing in one old job under a new version is still refused.
    world.labels(["j0"] + [f"k{i}" for i in range(10)])
    world.lock()
    world.predict("fp32", found=world.jobs)
    assert world.gate("fp32") == 2

    world.labels([f"k{i}" for i in range(10)])
    world.lock()
    world.predict("fp32", found=world.jobs)
    assert world.gate("fp32") == 0
    assert world.verdict() == "PASS"


def test_after_insufficient_the_same_artefact_needs_more_jobs(world, capsys):
    world.targets["min_jobs"] = world.targets["min_instances"] = 12
    world.save()
    world.lock()
    world.gate("fp32")
    assert world.verdict() == "INSUFFICIENT"
    assert world.gate("fp32") == 2
    assert "Add golden jobs" in capsys.readouterr().err

    world.labels(world.jobs + ["k0", "k1"])
    world.lock()
    world.predict("fp32", found=world.jobs)
    world.predict("other", found=world.jobs)
    assert world.gate("other") == 2
    assert "another artefact" in capsys.readouterr().err
    assert world.gate("fp32") == 0
    assert world.verdict() == "PASS"


def test_evaluate_refuses_golden_jobs(world, capsys):
    world.lock()
    assert world.evaluate("fp32") == 2
    assert "golden jobs are in this data" in capsys.readouterr().err


def test_evaluate_flags_a_recall_drop(world):
    world.predict("int8", found=world.jobs[:8])
    assert world.evaluate("int8", reference="fp32") == 0
    entry = world.output("evaluation.json")["classes"]["1"]
    assert entry["recall_drop"] == pytest.approx(0.2)
    assert entry["recall_drop_exceeded"]
    assert "verdict" not in entry


def test_an_unusable_output_folder_does_not_use_up_a_golden_run(world):
    world.lock()
    world.path("out").write_text("a file is in the way")
    assert world.gate("fp32") == 2
    assert not world.runs()


# --- inputs ---


@pytest.mark.parametrize("edit", [
    lambda t: t.update(agreed_by=None),
    lambda t: t.update(recall_drop_tolerance=None),
    lambda t: t["classes"][1]["recall"].update(floor=None),
    lambda t: t["classes"][1]["recall"].update(floor=0.9),
    lambda t: t["classes"][1].pop("precision"),
    lambda t: t["classes"][1]["false_suggestions_per_inspection"].update(ceiling=None)])
def test_gate_refuses_incomplete_targets(world, edit):
    world.lock()
    edit(world.targets)
    world.save()
    assert world.gate("fp32") == 2
    assert not world.runs()


def test_refuses_predictions_that_skip_a_photo(world, capsys):
    path = world.path("fp32.meta.json")
    meta = json.loads(path.read_text())
    meta["photo_ids"].pop()
    path.write_text(json.dumps(meta))
    assert world.evaluate("fp32") == 2
    assert "1 not processed" in capsys.readouterr().err


@pytest.mark.parametrize("extra", [
    {"score": 1.5}, {"box": [5, 5, 1, 1]}, {"class_id": 99}, {"job_id": "jx"},
    {"photo_id": "nope"}, {"model_version": "other"}])
def test_refuses_bad_prediction_rows(world, extra):
    world.predict("m", found=["j0"], **extra)
    assert world.evaluate("m") == 2


def test_shipped_config_refuses_to_gate(world):
    from pathlib import Path
    root = Path(__file__).parent.parent / "config"
    from inspection_assistant.evaluation import data
    for load, name in ((data.load_targets, "targets.yaml"),
                       (data.load_vision_config, "vision_config.yaml")):
        with pytest.raises(data.EvaluationError):
            load(root / name)


def test_git_state_reads_this_repository():
    assert len(cli.git_state()["git_sha"]) == 40
