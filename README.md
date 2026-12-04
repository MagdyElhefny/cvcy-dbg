# CVCY-DBG2 — Audit of a cattle re-identification model

Independent audit of a vendor's cow re-identification model for a milking-parlour gate logger:
claim verdicts, a farm-realistic evaluation, data issues, and a defended threshold.

## Reproduce everything

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python run_all.py
```

`python run_all.py` runs every stage in order and writes all outputs to `outputs/`.
Every number in the report must come from this command.

## Change a setting without editing files

```bash
python run_all.py --set evaluation.enroll_images=3
python run_all.py --set evaluation.herd_sizes="[10, 50, 200]" --out outputs/try_herds
python run_all.py --only checks          # run one stage while debugging
```

All settings live in `config.yaml`. A mistyped setting name stops the run with an error.

## Outputs

| File | Content |
|---|---|
| `outputs/claims.csv` | claim, verdict, evidence (deliverable) |
| `outputs/data_issues.csv` | affected ids, issue, evidence (deliverable) |
| `outputs/results.json` | every number produced, by stage |
| `outputs/folds.csv` | which animal is in which evaluation fold |
| `outputs/config_used.yaml` | exact settings of the run |
| `outputs/run_info.json` | command, time, settings fingerprint, library versions |

## Layout

```
run_all.py              the one command
config.yaml             all settings
src/config.py           loads settings, applies --set overrides
src/data.py             loads metadata + embeddings into one fixed shape
src/demo_data.py        synthetic data for testing the pipeline
src/utils.py            paths, seeded random generators, saving results
src/stages/checks.py           basic facts about the data
src/stages/audit.py            claim verdicts -> claims.csv
src/stages/inspect_data.py     data and label problems -> data_issues.csv
src/stages/evaluate.py         farm-realistic evaluation
src/stages/operating_point.py  threshold choice
kit/                    put the assignment kit here (not committed)
```

## Reproducibility

- One base `seed` in `config.yaml`. Each stage gets its own random generator derived from
  the seed and the stage name, so changing one stage never shifts another stage's results.
- Each run saves its exact settings and library versions next to its outputs.

## Status

| Stage | Status |
|---|---|
| checks | done |
| audit | claims listed with checking plans; verdicts to do |
| inspect_data | to do |
| evaluate | animal folds done; farm metrics to do |
| operating_point | to do |
| real-kit loader (`src/data.py`) | to do once the kit's file formats are known |

`data.source` is `demo` (synthetic data) until the real loader is written. Demo numbers say
nothing about the vendor's model.
