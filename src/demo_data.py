"""Synthetic data in the same shape as the real kit, to test the pipeline before the kit is loaded.

Numbers computed on this data mean nothing about the vendor's model.
Each fake cow has a "true" direction in embedding space; each video adds a shared
shift (same lighting and pose within a video) and each frame adds noise. That mimics
the real problem that frames from one video look more alike than frames from different days.
"""
import numpy as np
import pandas as pd


def make_demo_kit(rng, n_animals=60, dim=256):
    start = pd.Timestamp("2021-01-01 06:00")
    centres = rng.normal(size=(n_animals, dim))
    rows, embs = [], []
    for a in range(n_animals):
        for v in range(int(rng.integers(2, 6))):          # 2-5 videos per cow
            t0 = start + pd.Timedelta(days=int(rng.integers(0, 30)), minutes=int(rng.integers(0, 600)))
            video_shift = rng.normal(scale=0.5, size=dim)
            for f in range(int(rng.integers(5, 15))):     # 5-14 frames per video
                embs.append(centres[a] + video_shift + rng.normal(scale=0.7, size=dim))
                rows.append({
                    "image_id": f"img_{len(rows):05d}",
                    "animal_id": f"cow_{a:03d}",
                    "video_id": f"vid_{a:03d}_{v}",
                    "timestamp": t0 + pd.Timedelta(seconds=f),
                })
    emb = np.asarray(embs)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)      # unit length, like the vendor claims
    return pd.DataFrame(rows), emb
