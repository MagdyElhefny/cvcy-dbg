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