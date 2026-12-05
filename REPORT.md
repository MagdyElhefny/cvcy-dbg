# HerdID audit: is the vendor's model fit for the milking-gate logger?

Every number below comes from `python run_all.py` (seed 0) and is written to `outputs/`. Intervals are 95% bootstrap intervals over **animals** (all passages of one cow are resampled together).

## Memo to the farm manager

**Decision: no-go with the vendor's settings. Go for a supervised pilot under the conditions below.**

**Why not as delivered.** The 99.7% accuracy in the vendor's report was measured on the same 94 cows the model was trained on. We tested it on **42 cows it never saw**, the way the gate will use it: each cow registered from 5 photos, then recognised on later visits.

- The model picks the right cow for **97.0%** of passages [94.7, 98.8], not 99.7%. On new cows it makes about ten times more errors than the report suggests.
- At the vendor's threshold of 0.28, the gate almost never answers "unknown". An animal that is **not registered** gets logged as one of your cows in **46%** of its passages with a herd of 10, and **83%** with a herd of 30. Both kinds of error grow as the herd grows. 500 cows is not supported at this threshold.
- The data itself has errors: two cows each recorded under two ids, one mislabelled photo, and one id that covers two different cows.

**Conditions for a pilot**

1. **Use a threshold of 0.53, not 0.28.** We chose it on one group of cows and tested it on another. On the new cows, a registered cow is logged as the wrong cow in **0.1%** of passages [0.0, 1.5], and an unregistered animal is accepted in **2.9%** [0.0, 29.3].
2. **A person checks every "unknown".** Expect about **8%** of passages [2.8, 27.2].
3. **Start with a herd of about 15 to 30 cows, and recompute the threshold whenever the herd grows.** At 20 to 30 cows our rule already picks 0.575.
4. **Register every cow from at least 5 photos taken on different visits.** Use all the frames of a passage, not a single photo: single-photo decisions make more mistakes (wrong cow 3.6% vs 2.3% at a herd of 30).
5. **The vendor must deliver `model.pt`** (missing from what we received) and fix its train/test split.

**What to collect next**

- At least 4 weeks of gate video from your own herd, with true ids from ear tags or a manual check, so that error rates are measured on your cows.
- Passages of unregistered animals (visitors, newly bought cows), to measure how often they are accepted.
- More than 100 cows the model has never seen, to measure large herds instead of extrapolating to them.
- Outdoor or pasture images, if the camera will ever be used there.

**What the farm should expect at 0.53**

| Herd (registered cows) | Logged correctly | Wrong cow logged | "Unknown" | Unregistered animal accepted |
|---|---|---|---|---|
| 10 | 91.3% | 0.1% | 8.6% | 4.3% |
| 15 (held-out cows, median [2.5–97.5%]) | 91.7% [72.6, 96.9] | 0.1% [0.0, 1.5] | 8.2% [2.8, 27.2] | 2.9% [0.0, 29.3] |
| 30 | 91.2% | 0.6% | 8.2% | 9.1% |
| 500 (formula, not measured) | | 0.9–19.9% | 1.1–8.3% | 12.6–87.5% |

<div style="page-break-after: always;"></div>

## 1. Audit of the vendor's claims (`outputs/claims.csv`)

**Result: 10 supported, 4 contradicted, 1 cannot be checked.** The full evidence, with code lines and computed numbers, is in `claims.csv`.

| Claim | Verdict | Key evidence |
|---|---|---|
| C01 Recognises cows from a single top-down image | supported | New cows: rank-1 97.0% (passage), 95.5% [92.5, 98.1] (single image) |
| C02 Rank-1 99.7% on held-out test set | supported | Recomputed 655/657 = 0.9970, but on cows the model trained on |
| C03 EER 0.2% | supported | Recomputed 0.0017 over 2,533 genuine and 212,963 impostor test pairs |
| C04 ResNet-50 with ArcFace | supported | `model.py` L10–11, L20–31. `model.pt` missing, so the link to the embeddings is unverified |
| C05 Trained on 3,061 images of 94 cows | supported | `splits.csv` train split. 101 listed, 7 dropped for having fewer than 10 images (`prepare_data.py` L20–21) |
| C06 256-dimensional embedding | supported | `embeddings.npy` 6,751 × 256; `model.py` L14 |
| C07 L2-normalised, cosine similarity | supported | All norms 1.00000; `model.py` L17; `evaluate.py` L28 |
| C08 Test animals never seen in training | **contradicted** | 94/94 test animals are in train. `prepare_data.py` L27–28 splits images with `stratify=animal_id` |
| C09 Figures reflect new cows | **contradicted** | Follows from C08 |
| C10 657 test images, 94 animals | supported | `splits.csv` |
| C11 New cows registered from a few images, no retraining | supported | 5 images per cow, no retraining: rank-1 97.0% on new cows |
| C12 0.28 is the EER point | supported | Recomputed 0.2751, but chosen on the test set itself (`evaluate.py` L36, L42) |
| C13 False matches below 2% at 0.28 | **contradicted** | Per passage on new cows: wrong cow 0.9–2.3%, unregistered animals accepted 46–83% |
| C14 Robust to lighting, including pasture | cannot be checked | Indoor barn images only; ColorJitter (`model.py` L42) is augmentation, not evidence |
| C15 Supports herds up to 500 | **contradicted** | Formula at 500 cows and 0.28: wrong cow 2.9–20.7%, unregistered animals accepted 89–100% |

True claims count as much as false ones: the architecture, the counts and the vendor's own numbers all reproduce exactly from `embeddings/`. The problem is what those numbers measure.

## 2. Evaluation design: what the farm will experience

| Choice | Why |
|---|---|
| **Only cows the model never trained on**: 42 animals, 2,319 images, 1,210 passages. Excluded: the 101 animals in `train_animals.txt` and `cow_115` (the same cow as trained `cow_068`); merged `cow_136` into `cow_081` (Section 3). | New calves and bought cows are new to the model. Cows it trained on give over-optimistic scores, and the hidden check also uses unseen animals. |
| **A passage = all frames of one cow in one video, averaged**. Single image tested too (`--set evaluation.passage=image`). | The gate sees several frames per passage. |
| **Registration from the 5 earliest images.** Their videos are never used as queries; queries are later passages. | Mirrors registering a cow once and recognising it on later visits. No frame of a registration video leaks into the test. |
| **Open set**: random herds of 10, 20 and 30 (50 draws each). Every other usable cow acts as an unregistered visitor. | Unregistered animals do pass the gate. A closed-set rank-1 score hides this. |
| **Four outcomes per passage**: correct, wrong cow, unknown, unregistered accepted. | A wrong log is silent and costly. "Unknown" costs a person's time. They must be reported separately. |
| **Bootstrap over animals** (1,000 resamples) | Passages of one cow are not independent. Resampling images would give intervals that are too narrow. |
| **Beyond 30 cows: two formulas** built from measured impostor scores, one pooled and one per passage, shown as a range. | Only 42 new cows exist. We checked both formulas against the measured herds: at 0.28 they bracket the measured wrong-cow rate (0.9 / 1.5 / 2.3%) and unregistered acceptance (46 / 71 / 83%) at 10 / 20 / 30 cows. |

**Results at the vendor's threshold 0.28** (`outputs/eval_curves.csv`, figures in `outputs/figures/`):

| Herd | Correct | Wrong cow | Unknown | Unregistered accepted |
|---|---|---|---|---|
| 10 | 98.8% | 0.9% [0.3, 1.5] | 0.4% | 45.7% |
| 20 | 98.3% | 1.5% [0.5, 2.7] | 0.2% | 70.8% |
| 30 | 97.6% | 2.3% [0.8, 4.2] | 0.2% | 83.3% |

Closed-set rank-1 with all 42 new cows registered: **96.96% [94.65, 98.80]**, against the vendor's 99.7% on trained cows.

![Outcomes by threshold](outputs/figures/rates_vs_threshold.png)

## 3. Data issues (`outputs/data_issues.csv`, pictures in `outputs/evidence/`)

Six automatic checks, then a visual review of all 46 flagged cases, give **19 data problems, 13 model failures and 14 not an issue**. Each decision is recorded in `review.csv`. These checks found nothing: no missing or broken files, no identical files, no near-identical images under different ids, no time conflicts.

| Issue | Ids | Evidence | Type |
|---|---|---|---|
| One cow under two ids | `cow_068` = `cow_115` | Identical coat; cosine of id averages 0.985 (median across pairs −0.007); 12 videos each over the same month, never on the same day. `cow_068` is vendor-trained, so `cow_115` is **excluded** from the unseen set. | data |
| One cow re-registered | `cow_136` → `cow_081` | Identical coat; cosine 0.905; `cow_136` filmed Feb 10–19, `cow_081` from Feb 21; never together. **Merged** for evaluation. | data |
| Wrong label | `img_01714` (`cow_095`) | Shows `cow_001`: 5/5 nearest images are `cow_001` (cosine 0.946); 0.144 to its own cow. In the vendor's validation split. | data |
| One id, two cows | `cow_056` | Videos 2874–2875 show a black cow with small patches; videos 2876–2877 show a cow with a white band. Already excluded (fewer than 10 images). | data |
| Bad crops | `img_05581`, `img_05408` | Front of the cow out of frame; a large black triangle from a rotated crop | data |
| Look-alikes and hard images | 13 images, incl. `img_07043`, `img_05367` | Correct labels with low scores: black corners from rotated crops, unusual poses, mostly-black cows with one small white mark | model |

## 4. Operating point

**Rule.** Keep wrong-cow logs at or below 1% and unregistered acceptance at or below 5%, then log as many passages correctly as possible. A silent wrong log is worse than an "unknown" that a person checks. Both limits are settings in `config.yaml` that the farm can change.

**Chosen without peeking.** 30 times, we split the 42 new cows into two random halves, chose the threshold on one half (herd of 15) and measured it on the other half. The chosen threshold had a median of **0.528 [0.441, 0.635]**. The held-out results are in the memo table. The final threshold, **0.530**, applies the same rule to all 42 cows.

**As the herd grows**, the rule's threshold rises: 0.520 for 10 cows, 0.575 for 20 and 30. At a fixed 0.530, unregistered acceptance rises from 4.3% (10 cows) to 9.1% (30 cows). The threshold has to be recomputed as the herd changes.

![Errors versus herd size at 0.28](outputs/figures/rates_vs_herd_size.png)

## 5. What did not work, and limits

- **Same-video frames do not explain the vendor's numbers.** We expected near-duplicate frames to inflate them. Removing them leaves rank-1 at 655/657 and the EER at 0.0017. The real cause is that the test cows were in training.
- **The threshold is unstable on small samples.** Chosen on about 21 cows, it met the rule on the other half in only **60%** of the 30 splits. The farm should re-check it on its own herd.
- **The pooled formula overestimates** wrong-cow errors, and the per-passage formula underestimates unregistered acceptance. We report the range, not a single number. Beyond 42 cows everything is extrapolation.
- **Flip augmentation** (`model.py` L40–41) may make mirror-image coats look alike (`img_07043`). With no `model.pt` we cannot test this.
- **Placeholders.** The 5% share of unregistered passages, the 1% / 5% limits and the herd of 15 are assumptions. They should be set with the farm.

**Reproduce:** `python run_all.py`. Single-image variant: `python run_all.py --only evaluate --set evaluation.passage=image --out outputs/try_single_image`.
