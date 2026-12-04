"""Step 1 exploration: what do the vendor's split files say?
Run from the project folder:  python explore/check_splits.py
(Later, the numbers we use in the report move into the audit stage, so run_all.py reproduces them.)
"""
import pandas as pd

splits = pd.read_csv("kit/vendor/splits.csv", dtype=str)
meta = pd.read_csv("kit/data/metadata.csv", dtype=str)
txt_animals = set(open("kit/vendor/train_animals.txt").read().split())

# Add each image's video and its label from metadata, to compare with splits.csv
s = splits.merge(meta[["image_id", "animal_id", "video_id"]], on="image_id",
                 how="left", suffixes=("", "_meta"))

print("== Vendor splits (splits.csv)")
print(s.groupby("split").agg(images=("image_id", "size"),
                             animals=("animal_id", "nunique"),
                             videos=("video_id", "nunique")).to_string())

animals = {k: set(g["animal_id"]) for k, g in s.groupby("split")}
videos = {k: set(g["video_id"]) for k, g in s.groupby("split")}
train_a, test_a = animals.get("train", set()), animals.get("test", set())
train_v, test_v = videos.get("train", set()), videos.get("test", set())
print(f"\nTest animals also in train: {len(test_a & train_a)} of {len(test_a)}")
print(f"Test videos also in train:  {len(test_v & train_v)} of {len(test_v)}")
print(f"Images in splits.csv missing from metadata: {s['video_id'].isna().sum()}")
print(f"Images whose animal id differs between splits.csv and metadata: "
      f"{(s['animal_id'] != s['animal_id_meta']).sum()}")

print(f"\n== train_animals.txt: {len(txt_animals)} ids")
print(f"Same as the train-split animals: {txt_animals == train_a}")
print(f"  in txt but not in train split: {len(txt_animals - train_a)} e.g. {sorted(txt_animals - train_a)[:8]}")
print(f"  in train split but not in txt: {len(train_a - txt_animals)} e.g. {sorted(train_a - txt_animals)[:8]}")
for name, a in animals.items():
    print(f"  txt ids that appear in the {name} split: {len(txt_animals & a)}")

print("\n== All data (metadata.csv)")
print(f"Images: {len(meta)}, animals: {meta['animal_id'].nunique()}, videos: {meta['video_id'].nunique()}")
outside = meta[~meta["image_id"].isin(splits["image_id"])]
print(f"Images not in any vendor split: {len(outside)} from {outside['animal_id'].nunique()} animals")
unseen = meta[~meta["animal_id"].isin(txt_animals | train_a)]
print(f"Animals the vendor never trained on: {unseen['animal_id'].nunique()} "
      f"({len(unseen)} images, {unseen['video_id'].nunique()} videos)")
