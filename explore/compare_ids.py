"""Are two animal ids really the same cow? Compare when and where each id was filmed.
Run from the project folder:  python explore/compare_ids.py cow_068 cow_115

Reading the output:
  - two ids filmed at the same moment (or in the same video, if videos hold several cows)
    -> two different cows were at the gate together
  - one id's dates end where the other's begin -> likely one cow given a new id
"""

import sys

import pandas as pd

a, b = sys.argv[1], sys.argv[2]
meta = pd.read_csv("kit/data/metadata.csv", dtype=str)
meta["time"] = pd.to_datetime(
    meta["capture_date"] + " " + meta["capture_time"], errors="coerce"
)
trained = set(open("kit/vendor/train_animals.txt").read().split())

print(
    f"Most animals in one video (whole data): {meta.groupby('video_id')['animal_id'].nunique().max()}"
)
for x in (a, b):
    r = meta[meta["animal_id"] == x]
    status = "vendor-trained" if x in trained else "UNSEEN by the model"
    print(
        f"{x}: {len(r)} images, {r['video_id'].nunique()} videos, "
        f"days {r['capture_date'].min()} -> {r['capture_date'].max()}, {status}"
    )

ra = meta[meta["animal_id"] == a].dropna(subset=["time"]).sort_values("time")
rb = meta[meta["animal_id"] == b].dropna(subset=["time"]).sort_values("time")
print(f"Videos containing both ids: {len(set(ra['video_id']) & set(rb['video_id']))}")
print(
    f"Days on which both ids were filmed: {len(set(ra['capture_date']) & set(rb['capture_date']))}"
)
near = pd.merge_asof(
    ra[["time"]],
    rb[["time"]].assign(other=1),
    on="time",
    direction="nearest",
    tolerance=pd.Timedelta("60s"),
)
print(
    f"Images of {a} taken within 60 s of an image of {b}: {int(near['other'].notna().sum())} of {len(ra)}"
)
