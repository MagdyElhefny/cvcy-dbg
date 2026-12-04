"""Load the data every stage works on: one metadata table plus one embedding matrix.

Inside our code the data always has the same shape, whatever the kit's files look like:
  kit.meta : one row per image, columns image_id, animal_id, video_id, timestamp
  kit.emb  : array of shape (n_images, dim); row i is the embedding of kit.meta row i
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .demo_data import make_demo_kit
from .utils import resolve

REQUIRED_COLUMNS = ["image_id", "animal_id", "video_id", "timestamp"]


@dataclass
class Kit:
    meta: pd.DataFrame
    emb: np.ndarray
    source: str


def load_kit(cfg, rng):
    source = cfg["data"]["source"]
    if source == "demo":
        meta, emb = make_demo_kit(rng)
    elif source == "kit":
        meta, emb = load_real_kit(cfg)
    else:
        raise ValueError(f"data.source must be 'demo' or 'kit', got {source!r}")
    validate(meta, emb)
    return Kit(meta=meta.reset_index(drop=True), emb=emb, source=source)


def load_real_kit(cfg):
    """Read the real metadata and embeddings.

    TODO (Step 1): written once we have seen the real file formats.
    It must return the metadata with the column names in REQUIRED_COLUMNS
    (rename using cfg["data"]["columns"]) and the embeddings in the SAME row order.
    Match rows by image id, never by position, so a different file order
    cannot silently pair an image with the wrong embedding.
    """
    kit_dir = resolve(cfg["data"]["kit_dir"])
    found = []
    for sub in ["data", "embeddings", "vendor"]:
        folder = kit_dir / sub
        if folder.exists():
            files = sorted(p.relative_to(kit_dir).as_posix() for p in folder.rglob("*") if p.is_file())
            found.append(f"  {sub}/: {len(files)} files, e.g. {files[:5]}")
        else:
            found.append(f"  {sub}/: missing")
    raise NotImplementedError(
        "The loader for the real kit is not written yet (Step 1).\n"
        f"Looked in {kit_dir}:\n" + "\n".join(found) + "\n"
        "Run with data.source=demo until then."
    )


def validate(meta, emb):
    """Fail early and clearly if the data is not in the shape the stages expect."""
    missing = [c for c in REQUIRED_COLUMNS if c not in meta.columns]
    if missing:
        raise ValueError(f"Metadata is missing columns: {missing}")
    if emb.ndim != 2:
        raise ValueError(f"Embeddings must be a 2-D array, got shape {emb.shape}")
    if len(meta) != len(emb):
        raise ValueError(f"{len(meta)} metadata rows but {len(emb)} embeddings")
    if meta["image_id"].duplicated().any():
        dups = meta.loc[meta["image_id"].duplicated(), "image_id"].tolist()[:5]
        raise ValueError(f"Duplicate image ids, e.g. {dups}")
    if not np.isfinite(emb).all():
        raise ValueError("Embeddings contain NaN or infinite values")
