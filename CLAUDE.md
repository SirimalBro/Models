# Project rules: inspection defect assistant

## What this system is
An assistant inside a building-inspection app used in Australia. It does two things:
(a) suggests defects on inspection photos from the catalogue in catalogue/data
    (107 draft defects, which replace the 79 in the delivery plan);
(b) turns flagged checklist items into hedged narrative blocks that reference the NCC,
    the Victorian Guide to Standards and Tolerances, and pointers to AS 4349.1.
Every output is a suggestion. An inspector accepts, rejects or edits it.

## Hard rules
1. Licences. No GPL or AGPL code, weights or tools. That rules out ultralytics
   (including its RTDETR class) and albumentationsx. Pin albumentations==2.0.8, the
   last MIT release. licence_policy.yaml, approved by a person, holds three lists:
   allowed (MIT, BSD, Apache-2.0, ISC, PSF, PostgreSQL and similar permissive terms),
   denied (GPL, AGPL, and non-commercial or research-only terms), and named
   exceptions (for example an MPL-2.0 or LGPL library used unmodified). Before adding
   a package or a pretrained checkpoint, record its licence in LICENSES.md. If it is
   neither allowed nor a named exception, stop and ask. Only a person adds an
   exception, with a reason and a date.
2. One source of truth. catalogue/data/*.yaml defines classes, wording templates, area
   agents and standards hints. Class ids never change once the catalogue is approved. Generated assets
   (cvat_labels.json, WORDING_TEMPLATES.docx, id2label) are rebuilt with make_assets.py
   and never edited by hand.
3. Standards text. Never write, paraphrase or invent clause text, clause numbers or
   tolerance figures. Use only rows marked verified=yes. Never store or display
   Standards Australia text; AS items are pointers only.
4. Wording. Generated text is hedged. No pass or fail statements, no "complies",
   "non-compliant" or "defective", and no assigning of responsibility. The linter is
   the judge.
5. Configuration. Thresholds, weights and caps live in match_config.yaml and
   vision_config.yaml. They change only through ConfigGuard, with an actor and a
   reason. No magic numbers in code.
6. Data. Split by inspection job, never by photo. Golden jobs are never used for
   training, calibration, threshold tuning or choosing between models. They only
   confirm or reject, class by class, the one artefact already chosen on validation.
   A class that fails is gated again only on golden jobs no earlier run has scored.
   No client photos, names or addresses in the repository, logs or test fixtures.
7. Runtime. Inference runs on CPU. Training may use a GPU offline.
8. Reproducibility. Fixed seeds and pinned versions. Every artefact records the git
   SHA, the dataset manifest hash and the config hash.

## How to work
- Read the existing code and tests before writing. Names in these prompts come from
  the delivery plan; if the repository differs, say so and use the repository's names.
- Keep the existing tests green and add tests with every change. Small pull requests.
- Ask before any paid cloud job, stating hardware, timeout and estimated cost.
- If a rule above blocks the task, stop and report. Do not work around it.
