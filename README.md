# CVCY-DBG2: audit of a cattle re-identification model

Independent audit of a vendor's cow re-identification model for a milking-gate logger.
The findings are in **REPORT.md** (at most 5 pages, memo first).

## Reproduce every number

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python run_all.py
```

Put the kit in `kit/` (`vendor/`, `data/`, `embeddings/`). Every number in the report comes from
`python run_all.py` with `seed: 0`. It runs in under a minute.

Other runs used in the report:

```bash
# one image per passage instead of all frames of a video (claim C01)
python run_all.py --only evaluate --set evaluation.passage=image --out outputs/try_single_image
# the vendor's own evaluation, re-run from embeddings/ (gives the same output as eval_output.json)
python kit/vendor/evaluate.py
```

## Change a requirement without editing files

```bash
python run_all.py --set evaluation.enroll_images=3
python run_all.py --set operating_point.max_wrong_cow_rate=0.005 --out outputs/try_strict
python run_all.py --set evaluation.herd_sizes="[10, 20, 35]"
```

All settings live in `config.yaml`. A mistyped setting name stops the run with an error.

## Stages (run in this order)

| Stage | What it does | Main outputs |
|---|---|---|
| checks | Counts, embedding size and norms | `results.json` |
| inspect_data | Six data checks + your visual decisions in `review.csv` | `data_issues.csv`, `issue_candidates.csv`, `evidence/*.jpg` |
| evaluate | Farm evaluation on the 42 cows the model never trained on: random herds, unregistered visitors, bootstrap over animals, formula beyond 30 cows | `eval_curves.csv`, `eval_extrapolation.csv`, `figures/*.png` |
| operating_point | Threshold rule; chosen on half the cows and measured on the other half, 30 splits | `operating_point_splits.csv` |
| audit | One verdict per vendor claim, using all the results above | `claims.csv` |

Each run also writes `config_used.yaml` and `run_info.json` (command, library versions, settings fingerprint).

## Sample sizes

- Data: 6,751 images, 145 animals, 2,492 videos. Vendor split: 3,061 / 657 / 657 images, the same 94 animals in each part.
- Evaluation: 42 unseen animals (after excluding `cow_115` and merging `cow_136` into `cow_081`), 2,319 images, 1,210 passages.
- Herds of 10 / 20 / 30, with 50 random herds each. 1,000 bootstrap resamples over animals. 30 random splits for the operating point.

## Layout

```
run_all.py          the one command
config.yaml         all settings (PLACEHOLDER marks assumptions to agree with the farm)
review.csv          visual decisions on each flagged data case (Step 3)
notes.md            working notes
REPORT.md           report + memo
src/                loader (data.py), helpers, stages/
explore/            one-off checks used during the audit (check_splits.py, compare_ids.py, peek_kit.py)
kit/                assignment kit (not committed)
```
