## Vendor split (explore/check_splits.py)
- Split is by IMAGE, not by animal: train 3061 img / 94 animals / 1519 videos;
  val 657 / 94 / 543; test 657 / 94 / 544.
- All 94 test animals are also in train -> C08 ("test animals never seen
  during training") and C09 ("figures reflect new cows") are CONTRADICTED.
- 385 of 544 test videos also appear in train -> near-identical frames of
  the same video on both sides.
- C05 (3,061 train images of 94 cows) and C10 (657 test images, 94 animals)
  match splits.csv -> SUPPORTED (pending train.py: which list it trains on).
- train_animals.txt lists 101 animals: the 94 train-split animals + 7 that are
  not in the train split (cow_006, cow_037, cow_056, cow_066, cow_117,
  cow_119, cow_133). Check train.py for why.
- Data: 145 animals, 6751 images, 2492 videos. Vendor splits use 4375 images.
- 44 animals (2339 images, 1067 videos) are in neither splits.csv nor
  train_animals.txt -> the ONLY animals the model never trained on.
  All farm evaluation must use these.

## train_log.csv
- 20 epochs. val_rank1 = 97.3% after epoch 1, 99.2-99.5% from epoch 3 on;
  train_loss falls to 0.0014 (memorising).
- Val has the same 94 animals as train, so val_rank1 measures re-recognising
  known cows, not new ones.


  ## vendor/config.yaml
- seed 42; val 0.15, test 0.15; min_images 10; resnet50, 256-dim, 224 px;
  20 epochs, ArcFace scale 30, margin 0.5. No threshold in the config.

## prepare_data.py
- L3-4 docstring promises "test animals are never seen during training".
- L18-19 keeps the 101 animals in train_animals.txt.
- L20-21 drops animals with < 10 images -> explains 101 -> 94. The 7 extra
  animals (cow_006 ...) were NEVER trained on (only 37 images in total).
- L27-28 train_test_split on IMAGES with stratify=animal_id -> every animal
  is put in train, val AND test. No grouping by video either.
  -> the code does the opposite of the docstring and the report (C08, C09).

## model.py
- L10-11 ResNet-50 (ImageNet weights); L14 Linear 2048->256 + BatchNorm
  -> C04 (ResNet-50) and C06 (256-dim) SUPPORTED by code.
- L17 F.normalize -> C07 (L2-normalised) SUPPORTED.
- L20-31 ArcFace, margin 0.5, scale 30 -> C04 (ArcFace) SUPPORTED.
- L42 ColorJitter is the only lighting-related element: augmentation,
  not evidence of outdoor robustness (C14).

## train.py
- L56 trains on the train split only (3,061 images, 94 classes, L52)
  -> C05 SUPPORTED.
- L57-58, L87 val rank-1 = val images vs train gallery: the same 94 animals
  -> measures known cows (explains 97% after epoch 1).
- L92 saves the last epoch; test split never used in training (good).

## embed.py
- L19, L32-37 embeds every image in metadata.csv (6751); L41-42 saves
  float32 embeddings + index.csv in metadata order.

## evaluate.py
- L3-5 docstring says "held-out test animals" -> false (see prepare_data).
- L23 gallery = ALL train images (~33 per animal), not "a few images" (C11).
- L28 nearest neighbour by dot product = cosine (embeddings unit length).
  Closed set: every test cow is in the gallery; "unknown" is never tested.
  385 of 544 test videos are also in train -> near-duplicate frames.
- L31-32 EER over all pairs of test images; k=1 so no self-pairs.
- L34 any same-animal pair counts as genuine, including frames of the same video.
- L36, L42 the EER threshold is chosen ON THE TEST SET -> 0.2751 (0.28).
- L45 overwrites eval_output.json when run.

## Suggested verdicts so far
- C04, C05, C06, C07, C10: SUPPORTED.
- C08, C09: CONTRADICTED (prepare_data.py L27-28; 94/94 test animals in train).
- C02, C03, C12: numbers reproducible (check below), but measured on seen
  animals and same-video pairs -> decide wording after re-running.
- C14: CANNOT BE CHECKED (indoor data only).
- C01, C11, C13, C15: decide after the farm evaluation (Step 4).


## model.pt
- Not in the kit, although the brief lists it. So embed.py cannot be re-run:
  C04/C06/C07 are supported by the code and by the embeddings' shape and norms,
  but we cannot prove embeddings/ was produced by this model.py.
  Does not block the audit: every number comes from embeddings/.

  - Vendor evaluate.py re-run: identical to eval_output.json -> numbers reproduce from embeddings/.
  


  ## Step 3 checks with nothing found
- No missing, unreadable or tiny image files; no byte-identical files.
- No near-identical images (cosine >= 0.995) under different animal ids.
- No videos spanning two days; no animal in two videos at the same time.
- META-001 = the same 7 animals the vendor dropped (< 10 images, 37 images total).



## Step 3 review (46 candidates): 19 data problems, 13 model failures, 14 not an issue
- Data problems: cow_068 = cow_115 and cow_081 = cow_136 (same cow, two ids);
  img_01714 labelled cow_095 but shows cow_001; cow_056 mixes two different cows;
  two bad crops (front cut off, large black triangle).
- Model failures: mostly correct images the model scores low. Many have black
  corners from rotated crops. Look-alikes are mostly black cows with one small
  white mark. LBL-012 looks like a mirror image of cow_017: training used
  horizontal + vertical flips (model.py L40-41), which may teach the model that
  a mirrored coat is the same cow. Hypothesis only: model.pt is missing, so it
  cannot be tested.
- For Step 4: drop cow_115 (it is vendor-trained cow_068), merge cow_081 + cow_136.


## Step 4: farm evaluation on 42 unseen animals (1210 passages, register from 5 earliest images)
- Rank-1 on new cows (all 42 registered, no threshold): 96.96% [94.65, 98.80]
  vs vendor 99.7% on cows it trained on -> about 10x more errors on new cows.
- At the vendor threshold 0.28 the gate almost never says "unknown" (0.2-0.4%):
  herd 10: correct 98.8%, wrong cow 0.9% [0.3, 1.5], unregistered accepted 45.7%
  herd 20: correct 98.3%, wrong cow 1.5% [0.5, 2.7], unregistered accepted 70.8%
  herd 30: correct 97.6%, wrong cow 2.3% [0.8, 4.2], unregistered accepted 83.3%
- Both errors grow with the herd. Formula range (it brackets the measured values
  at 10/20/30): herd 500 at 0.28 -> wrong cow 2.9-20.7%, unregistered accepted 89-100%.
- Leaning: C11 supported (5 images, no retraining, 97% rank-1 on new cows);
  C13 contradicted for the farm (unregistered animals accepted 46-83%, not < 2%);
  C15 not achievable at 0.28 according to the formula; 500 cannot be measured (42 animals).


  - Single image per passage (--set evaluation.passage=image, outputs/try_single_image):
  rank-1 on new cows 95.45% [92.46, 98.07]; at 0.28, herd 30: wrong cow 3.6% [1.3, 6.0],
  unregistered accepted 81.5%. Averaging a video's images lowers errors (2.3% vs 3.6%).
- Leaning: C01 supported in principle (a single top-down image identifies most new cows)
  but at ~95%, not the 99.7% the report implies.

  ## Step 5: operating point (rule: wrong cow <= 1%, unregistered accepted <= 5%, then max correct)
- Chosen on one half of the new cows, measured on the other half, 30 random splits, herd 15:
  threshold median 0.528 [0.441, 0.635]; held-out: correct 91.7% [72.6, 96.9],
  wrong cow 0.1% [0.0, 1.5], unknown 8.2% [2.8, 27.2], unregistered accepted 2.9% [0.0, 29.3].
  The rule held on the held-out half in only 60% of splits: a threshold tuned on ~20 cows is unstable.
- Final threshold 0.530 (all 42 new cows, herd 15). At 0.530: herd 10/20/30 -> wrong cow
  0.1/0.5/0.6%, unregistered accepted 4.3/8.1/9.1%, unknown ~8.5%. The rule alone would pick
  0.575 at herds 20-30: the threshold must rise as the herd grows.
- Herd 500 at 0.530 (formula): wrong cow 0.9-19.9%, unregistered accepted 12.6-87.5%.
- Claims settled: 10 supported, 4 contradicted (C08, C09, C13, C15), 1 cannot be checked (C14).