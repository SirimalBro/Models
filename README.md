# Inspection defect assistant

Suggests defects on building-inspection photos and drafts hedged report text. The rules
for this repository are in [CLAUDE.md](CLAUDE.md).

Built so far: the evaluation harness and promotion gate, a draft defect catalogue that a
senior inspector has not checked yet, and the rules for choosing a standards edition. There is
no detector, matcher, clause text or app yet.

## Set up

```bash
pip install -e '.[dev]' && pytest
```

## Evaluation harness

One scorer judges every detector artefact, so results stay comparable.

| Command | Use it for |
|---|---|
| `inspection-eval lock` | Fix the golden jobs and their labels under a new version |
| `inspection-eval evaluate` | Score validation or shadow data; refuses golden jobs |
| `inspection-eval gate` | Score golden jobs and judge each class |

`gate` writes `gate_report.md`, `gate_report.json` and `config_proposal.json`. The proposal
changes nothing by itself: an admin must approve it, and the service that applies approved
changes is not built yet.

### Inputs

- **Ground truth**: a COCO file. Each image also needs `job_id` and `area`.
- **`predictions.jsonl`**: one detection per line with `photo_id`, `job_id`, `class_id`,
  `score`, `box` (x1, y1, x2, y2 in the same pixels as the labels), `embedding_id` and
  `model_version`. Optional: `confidence` (calibrated, as shown to the inspector) and
  `unfamiliar` (true or false).
- **`predictions.meta.json`**, beside it: `model_version`, `artefact_sha256`,
  `dataset_manifest_sha256`, `score_floor` and `photo_ids`, the photos processed. A skipped
  photo would otherwise look like one with nothing found.
- **`config/vision_config.yaml`** and **`config/targets.yaml`**. Both ship without classes,
  and the targets are blank. The harness refuses to run until people fill them in.

### Verdicts

- **INSUFFICIENT**: too few golden boxes or jobs, or the targets were met but a 95% bound was
  not. The class stays off. Add golden jobs under a new lock version and score the same
  artefact again.
- **FAIL**: an observed target was missed, or recall fell too far from the reference (fp32).
  The class stays off, and can be gated again only on golden jobs it was never scored on.
- **PASS**: everything was met.

Every gate run is added to `splits/golden_runs.jsonl` before its result is shown. Commit that
file each time: the reuse rules depend on it.

### How things are counted

- A box is found at IoU 0.3 or more. A second detection of the same box is a false suggestion.
- A job counts towards job-level recall only if a detection matched a real box in it. A false
  suggestion elsewhere in the job does not count.
- The gate measures false suggestions only on golden jobs marked `random`.
- Intervals resample whole jobs. When every job gives the same result, such as no false
  suggestions at all, the bound shows no uncertainty. Reports mark this with an asterisk.

## Defect catalogue (draft)

- `catalogue/data/defects.yaml`: 107 draft defects in 19 areas, each with a judgement of
  whether a photo can show it.
- `catalogue/data/checklist_map.csv`: the 508 checklist items in the stage and handover
  templates, each linked to the defects it may mean. `kind` is `one`, `choose` (the inspector
  picks), `broad` (a room or trade) or `progress` (not a defect).

Both are drafts. `inspection_assistant.catalogue` maps an item to a defect only when a person
has approved the catalogue and checked that row. The items came from
`tools/extract_checklist.py`, which reads headings only. The templates themselves stay out of
this repository, because they hold names and contact details.

## Standards: which edition applies

`inspection_assistant.standards` answers two questions:

- `applicable_edition(source, state, dates)` returns one edition, `either` (a transition
  period), `not_held` (older than every edition held) or `unknown`, always with a reason.
- `compare(tolerance, measurement, ...)` returns `within` or `outside` only when the edition,
  time limit, unit and measuring method all fit. Otherwise it returns no result and says why.

`standards/data/sources.yaml` holds the edition dates. They are unverified, so every answer is
`unknown` until a person checks each row against the regulator's page. `tolerances.csv` is
empty: figures come from a person, with a clause and an edition.

Not built yet: loading clause text, looking up a clause, and removing a source on request.
