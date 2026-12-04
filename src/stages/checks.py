"""Stage: basic facts about the data. These feed several claims (counts, embedding size, normalisation)."""
import numpy as np
import pandas as pd


def run(ctx):
    meta, emb = ctx.kit.meta, ctx.kit.emb
    norms = np.linalg.norm(emb, axis=1)
    per_animal = meta.groupby("animal_id").size()
    videos_per_animal = meta.groupby("animal_id")["video_id"].nunique()
    animals_per_video = meta.groupby("video_id")["animal_id"].nunique()
    times = pd.to_datetime(meta["timestamp"], errors="coerce")

    res = {
        "data_source": ctx.kit.source,
        "n_images": len(meta),
        "n_animals": meta["animal_id"].nunique(),
        "n_videos": meta["video_id"].nunique(),
        "embedding_dim": emb.shape[1],
        "embedding_norm_min": norms.min(),
        "embedding_norm_max": norms.max(),
        "share_unit_norm": float(np.mean(np.abs(norms - 1) < 1e-3)),
        "images_per_animal": _spread(per_animal),
        "videos_per_animal": _spread(videos_per_animal),
        "animals_per_video": _spread(animals_per_video),
        "unreadable_timestamps": int(times.isna().sum()),
        "first_capture": str(times.min()),
        "last_capture": str(times.max()),
    }
    print(f"  {res['n_images']} images, {res['n_animals']} animals, {res['n_videos']} videos, "
          f"dim {res['embedding_dim']}, unit-norm share {res['share_unit_norm']:.3f}")
    return res


def _spread(series):
    return {"min": int(series.min()), "median": float(series.median()), "max": int(series.max())}
