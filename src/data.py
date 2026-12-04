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
    """Read kit/data/metadata.csv and kit/embeddings/{embeddings.npy, index.csv}.

    index.csv row i names the image of embeddings.npy row i. We match images to
    embeddings by image id, never by position, so a different file order cannot
    silently pair an image with the wrong embedding.
    """
    d, cols = cfg["data"], cfg["data"]["columns"]

    # Metadata: read ids as text, rename to our internal names, join date + time.
    meta = pd.read_csv(resolve(d["metadata_path"]), dtype=str)
    meta = meta.rename(
        columns={
            cols["image"]: "image_id",
            cols["animal"]: "animal_id",
            cols["video"]: "video_id",
        }
    )
    meta["timestamp"] = pd.to_datetime(
        meta[cols["date"]] + " " + meta[cols["time"]], errors="coerce"
    )

    # Embeddings and the index saying which image each row belongs to.
    emb_dir = resolve(d["embeddings_path"])
    emb = np.load(emb_dir / "embeddings.npy")
    index = pd.read_csv(emb_dir / "index.csv", dtype=str)
    if len(index) != len(emb):
        raise ValueError(
            f"index.csv has {len(index)} rows but embeddings.npy has {len(emb)}"
        )
    if index["image_id"].duplicated().any():
        raise ValueError("index.csv lists the same image id more than once")

    # Every image in the metadata needs exactly one embedding, and vice versa.
    in_meta, in_index = set(meta["image_id"]), set(index["image_id"])
    if in_meta != in_index:
        raise ValueError(
            f"{len(in_meta - in_index)} metadata images have no embedding; "
            f"{len(in_index - in_meta)} embeddings have no metadata"
        )

    row_of_image = pd.Series(np.arange(len(index)), index=index["image_id"])
    emb = emb[row_of_image.loc[meta["image_id"]].to_numpy()].astype(np.float64)
    return meta, emb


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
