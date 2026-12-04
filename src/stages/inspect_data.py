"""Stage: problems in the data or labels -> data_issues.csv (columns: affected_ids, issue, evidence).

How it works:
  1. Checks flag CANDIDATES -> outputs/issue_candidates.csv, and a picture for each one
     in outputs/evidence/<candidate_id>.jpg.
  2. You look at each picture and write your decision in review.csv (project folder).
     Start from outputs/review_template.csv. Allowed decisions:
       data problem   the label, metadata or image itself is wrong
       model failure  the data is right but the model confuses it
       not an issue
  3. This stage then writes outputs/data_issues.csv from your decisions.
review.csv is committed with the code, so the deliverable is reproducible.
"""

import hashlib

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

from ..utils import resolve

DECISIONS = {"data problem", "model failure", "not an issue"}
THUMB = 150  # thumbnail size in evidence pictures (pixels)
BLOCK = 1000  # images per block when comparing every image with every other


def run(ctx):
    cfg = ctx.cfg["inspect"]
    meta = ctx.kit.meta
    emb = ctx.kit.emb.astype(np.float32)
    images_dir = resolve(cfg["images_path"]) if ctx.kit.source == "kit" else None
    evidence_dir = ctx.out_dir / "evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    stats = {}

    found = (
        check_files(meta, images_dir, cfg, stats)
        + check_metadata(meta, cfg)
        + check_near_duplicates(meta, emb, cfg, stats)
        + check_labels(meta, emb, cfg)
        + check_close_animals(meta, emb, cfg, stats)
        + check_outliers(meta, emb, cfg, stats)
    )

    # Number the candidates and draw a picture for each.
    info = meta.set_index("image_id")
    counters, rows = {}, []
    for c in found:
        counters[c["prefix"]] = counters.get(c["prefix"], 0) + 1
        cid = f"{c['prefix']}-{counters[c['prefix']]:03d}"
        picture = ""
        if c["images"]:
            picture = f"evidence/{cid}.jpg"
            draw_evidence(
                evidence_dir / f"{cid}.jpg",
                f"{cid}  {c['check']}",
                c["images"],
                info,
                images_dir,
            )
        rows.append(
            {
                "candidate_id": cid,
                "check": c["check"],
                "affected_ids": c["affected_ids"],
                "detail": c["detail"],
                "evidence_image": picture,
            }
        )
    cand = pd.DataFrame(
        rows,
        columns=["candidate_id", "check", "affected_ids", "detail", "evidence_image"],
    )
    cand = add_review(cand, resolve(cfg["review_file"]))
    cand.to_csv(ctx.out_dir / "issue_candidates.csv", index=False)
    cand[["candidate_id", "check", "affected_ids", "decision", "note"]].to_csv(
        ctx.out_dir / "review_template.csv", index=False
    )

    issues = cand[cand["decision"].isin(["data problem", "model failure"])]
    pd.DataFrame(
        {
            "affected_ids": issues["affected_ids"],
            "issue": "[" + issues["decision"] + "] " + issues["check"],
            "evidence": issues["detail"]
            + " | picture: "
            + issues["evidence_image"]
            + " | review: "
            + issues["note"],
        }
    ).to_csv(ctx.out_dir / "data_issues.csv", index=False)

    reviewed = int((cand["decision"] != "not reviewed").sum())
    by_check = cand["candidate_id"].str.split("-").str[0].value_counts().to_dict()
    print(
        f"  {len(cand)} candidates {by_check}, {reviewed} reviewed -> {len(issues)} issues in data_issues.csv"
    )
    return {
        "candidates": len(cand),
        "candidates_by_check": by_check,
        "reviewed": reviewed,
        "data_problems": int((cand["decision"] == "data problem").sum()),
        "model_failures": int((cand["decision"] == "model failure").sum()),
        **stats,
    }


# ---------- checks: each returns a list of candidates ----------
# candidate = {prefix, check, affected_ids, detail, images}; images = [(row label, [image ids]), ...]


def check_files(meta, images_dir, cfg, stats):
    """Missing, unreadable, tiny, or byte-identical image files."""
    if images_dir is None:
        return []
    by_hash, sizes, missing, broken = {}, {}, [], []
    for iid in meta["image_id"]:
        path = images_dir / f"{iid}.jpg"
        if not path.exists():
            missing.append(iid)
            continue
        data = path.read_bytes()
        by_hash.setdefault(hashlib.md5(data).hexdigest(), []).append(iid)
        try:
            with Image.open(path) as im:
                sizes[iid] = im.size
        except Exception:
            broken.append(iid)
    if sizes:
        w, h = np.array(list(sizes.values())).T
        stats["image_width_median"], stats["image_height_median"] = float(
            np.median(w)
        ), float(np.median(h))

    out = []
    if missing:
        out.append(
            cand(
                "FILE",
                "image file missing",
                missing,
                f"{len(missing)} images in metadata.csv have no file",
            )
        )
    if broken:
        out.append(
            cand(
                "FILE",
                "image file unreadable",
                broken,
                f"{len(broken)} files cannot be opened",
            )
        )
    small = sorted(
        i for i, (w, h) in sizes.items() if min(w, h) < cfg["min_image_side"]
    )
    if small:
        out.append(
            cand(
                "FILE",
                f"image smaller than {cfg['min_image_side']} px",
                small,
                f"{len(small)} images",
                [("small", small[:6])],
            )
        )

    animal = meta.set_index("image_id")["animal_id"]
    groups = sorted(
        (g for g in by_hash.values() if len(g) > 1),
        key=lambda g: (animal[g].nunique() == 1, g),
    )  # different animals first
    stats["identical_file_groups"] = len(groups)
    for g in groups[: cfg["max_pairs"]]:
        animals = sorted(set(animal[g]))
        what = "with different animal ids" if len(animals) > 1 else "of one animal"
        out.append(
            cand(
                "DUPFILE",
                f"byte-identical image files {what}",
                g,
                f"{len(g)} identical files; animals {animals}",
                [("identical", g[:6])],
            )
        )
    return out


def check_metadata(meta, cfg):
    out = []
    bad_time = meta.loc[meta["timestamp"].isna(), "image_id"].tolist()
    if bad_time:
        out.append(
            cand(
                "META",
                "missing or unreadable capture date/time",
                bad_time,
                f"{len(bad_time)} images",
            )
        )

    counts = meta["animal_id"].value_counts()
    few = sorted(counts[counts < cfg["min_images_per_animal"]].index)
    if few:
        first = meta.drop_duplicates("animal_id").set_index("animal_id")["image_id"]
        out.append(
            cand(
                "META",
                f"animals with fewer than {cfg['min_images_per_animal']} images",
                few,
                ", ".join(f"{a}: {counts[a]}" for a in few),
                [("one each", list(first[few])[:6])],
            )
        )

    days = (
        meta.dropna(subset=["timestamp"])
        .groupby("video_id")["timestamp"]
        .apply(lambda s: s.dt.date.nunique())
    )
    multi_day = sorted(days[days > 1].index)
    if multi_day:
        out.append(
            cand(
                "META",
                "videos spanning more than one day",
                multi_day,
                f"{len(multi_day)} videos",
            )
        )

    # One animal cannot be in two different videos at the same moment.
    timed = meta.dropna(subset=["timestamp"])
    n_videos = timed.groupby(["animal_id", "timestamp"])["video_id"].nunique()
    clashes = sorted(n_videos[n_videos > 1].index)
    if clashes:
        examples = []
        for a, ts in clashes[:4]:
            rows = timed[
                (timed["animal_id"] == a) & (timed["timestamp"] == ts)
            ].drop_duplicates("video_id")
            examples.append((f"{a}", rows["image_id"].tolist()[:6]))
        out.append(
            cand(
                "META",
                "same animal in two videos at the same time",
                [f"{a}@{ts}" for a, ts in clashes[:20]],
                f"{len(clashes)} animal/time combinations appear in more than one video",
                examples,
            )
        )
    return out


def check_near_duplicates(meta, emb, cfg, stats):
    """Pairs of images with almost the same embedding, other than frames of one cow in one video."""
    animal, video, ids = (
        meta[c].to_numpy() for c in ["animal_id", "video_id", "image_id"]
    )
    thr = cfg["duplicate_cosine"]
    a_all, b_all, s_all = [], [], []
    for start in range(0, len(emb), BLOCK):
        block = emb[start : start + BLOCK] @ emb.T
        i, j = np.nonzero(block >= thr)
        a, b = i + start, j
        keep = (b > a) & ~((animal[a] == animal[b]) & (video[a] == video[b]))
        a_all.append(a[keep])
        b_all.append(b[keep])
        s_all.append(block[i[keep], j[keep]])
    a, b, s = np.concatenate(a_all), np.concatenate(b_all), np.concatenate(s_all)
    order = np.lexsort((b, a, -s))
    a, b, s = a[order], b[order], s[order]
    diff = animal[a] != animal[b]
    stats["near_duplicate_pairs_different_animal"] = int(diff.sum())
    stats["near_duplicate_pairs_same_animal_other_video"] = int((~diff).sum())

    out = []
    for x, y, sim in list(zip(a[diff], b[diff], s[diff]))[: cfg["max_pairs"]]:
        out.append(
            cand(
                "DUP",
                "near-identical images with different animal ids",
                [f"{ids[x]} ({animal[x]})", f"{ids[y]} ({animal[y]})"],
                f"cosine {sim:.4f}; videos {video[x]}, {video[y]}",
                [("pair", [ids[x], ids[y]])],
            )
        )
    if (~diff).any():
        same = list(zip(a[~diff], b[~diff], s[~diff]))
        out.append(
            cand(
                "DUP",
                "near-identical images of one animal in different videos",
                [f"{ids[x]}+{ids[y]}" for x, y, _ in same[:20]],
                f"{len(same)} pairs with cosine >= {thr}",
                [(f"{sim:.4f}", [ids[x], ids[y]]) for x, y, sim in same[:4]],
            )
        )
    return out


def check_labels(meta, emb, cfg):
    """Images whose nearest neighbours from OTHER videos mostly belong to one other animal."""
    animal, video, ids = (
        meta[c].to_numpy() for c in ["animal_id", "video_id", "image_id"]
    )
    k, votes = cfg["neighbours"], cfg["min_neighbour_votes"]
    flagged = []
    for start in range(0, len(emb), BLOCK):
        rows = np.arange(start, min(start + BLOCK, len(emb)))
        block = emb[rows] @ emb.T
        block[video[rows][:, None] == video[None, :]] = (
            -np.inf
        )  # also removes the image itself
        nearest = np.argsort(-block, axis=1, kind="stable")[:, :k]
        for r, row in enumerate(rows):
            nb = nearest[r][np.isfinite(block[r, nearest[r]])]
            if len(nb) < k:
                continue
            names, counts = np.unique(animal[nb], return_counts=True)
            top = names[counts.argmax()]
            if top == animal[row] or counts.max() < votes:
                continue
            own = np.flatnonzero((animal == animal[row]) & np.isfinite(block[r]))
            own = own[np.argsort(-block[r, own], kind="stable")][:4]
            score = float(block[r, nb[animal[nb] == top]].mean())
            best_own = float(block[r, own[0]]) if len(own) else float("nan")
            flagged.append((score, row, top, int(counts.max()), nb, own, best_own))
    flagged.sort(key=lambda f: (-f[0], f[1]))

    out = []
    for score, row, top, n, nb, own, best_own in flagged[: cfg["top_n"]]:
        out.append(
            cand(
                "LBL",
                "label may be wrong: looks like another animal",
                [f"{ids[row]} ({animal[row]})"],
                f"labelled {animal[row]}; {n} of {k} nearest images from other videos are {top} "
                f"(mean cosine {score:.3f}); closest {animal[row]} image from another video {best_own:.3f}",
                [
                    ("image", [ids[row]]),
                    ("neighbours", list(ids[nb])),
                    (f"own: {animal[row]}", list(ids[own])),
                ],
            )
        )
    return out


def check_close_animals(meta, emb, cfg, stats):
    """The animal pairs whose average embeddings are most alike: one cow under two ids, or look-alikes."""
    names = np.array(sorted(meta["animal_id"].unique()))
    centres = np.stack(
        [emb[(meta["animal_id"] == a).to_numpy()].mean(0) for a in names]
    )
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    sim = centres @ centres.T
    iu = np.triu_indices(len(names), k=1)
    pair_sims = sim[iu]
    stats["animal_pair_cosine_median"] = float(np.median(pair_sims))
    order = np.argsort(-pair_sims, kind="stable")[: cfg["top_n"]]
    out = []
    for o in order:
        a, b = names[iu[0][o]], names[iu[1][o]]
        out.append(
            cand(
                "TWO",
                "two animal ids look alike (same cow twice, or look-alikes)",
                [a, b],
                f"cosine between the two animals' averages {pair_sims[o]:.3f} "
                f"(median over all animal pairs {stats['animal_pair_cosine_median']:.3f})",
                [(a, examples(meta, a)), (b, examples(meta, b))],
            )
        )
    return out


def check_outliers(meta, emb, cfg, stats):
    """Images least like the rest of their own animal: bad crop, wrong cow, two cows, no cow."""
    animal = meta["animal_id"].to_numpy()
    names, idx, counts = np.unique(animal, return_inverse=True, return_counts=True)
    sums = np.zeros((len(names), emb.shape[1]), dtype=np.float64)
    np.add.at(sums, idx, emb)
    rest = sums[idx] - emb  # the animal's other images
    valid = counts[idx] > 1
    sim = np.full(len(emb), np.nan)
    sim[valid] = (emb[valid] * rest[valid]).sum(1) / np.linalg.norm(rest[valid], axis=1)
    stats["own_animal_cosine_median"] = float(np.nanmedian(sim))
    order = np.argsort(np.where(valid, sim, np.inf), kind="stable")[: cfg["top_n"]]
    ids = meta["image_id"].to_numpy()
    out = []
    for i in order:
        others = np.flatnonzero((animal == animal[i]) & (np.arange(len(emb)) != i))
        typical = others[np.argsort(-(emb[others] @ emb[i]), kind="stable")][:4]
        out.append(
            cand(
                "OUT",
                "image unlike the rest of its animal",
                [f"{ids[i]} ({animal[i]})"],
                f"cosine to its animal's other images {sim[i]:.3f} "
                f"(median over all images {stats['own_animal_cosine_median']:.3f})",
                [("image", [ids[i]]), (f"closest {animal[i]}", list(ids[typical]))],
            )
        )
    return out


# ---------- helpers ----------


def cand(prefix, check, affected, detail, images=None):
    return {
        "prefix": prefix,
        "check": check,
        "affected_ids": ", ".join(map(str, affected)),
        "detail": detail,
        "images": images or [],
    }


def examples(meta, animal_id, n=4):
    """Up to n images of one animal, each from a different video, earliest first."""
    rows = meta[meta["animal_id"] == animal_id].sort_values(["timestamp", "image_id"])
    return rows.drop_duplicates("video_id")["image_id"].tolist()[:n]


def add_review(cand_table, review_path):
    """Attach your decisions from review.csv. A decision only counts if its candidate still
    flags the same ids, so changed settings can never silently reuse an old decision."""
    cand_table["decision"], cand_table["note"] = "not reviewed", ""
    if not review_path.exists():
        return cand_table
    review = pd.read_csv(review_path, dtype=str).fillna("")
    review = review[
        ~review["decision"].isin(["", "not reviewed"])
    ]  # rows you haven't decided yet
    bad = set(review["decision"]) - DECISIONS
    if bad:
        raise ValueError(
            f"{review_path.name}: unknown decisions {sorted(bad)}; use one of {sorted(DECISIONS)}"
        )
    review = review.set_index("candidate_id")
    for i, row in cand_table.iterrows():
        cid = row["candidate_id"]
        if cid not in review.index:
            continue
        if review.at[cid, "affected_ids"] != row["affected_ids"]:
            raise ValueError(
                f"{review_path.name}: {cid} now flags different ids than when you reviewed it. "
                "Review it again from outputs/review_template.csv."
            )
        cand_table.at[i, "decision"] = review.at[cid, "decision"]
        cand_table.at[i, "note"] = review.at[cid, "note"]
    return cand_table


def draw_evidence(path, title, rows, info, images_dir):
    """One picture: a row of thumbnails per group, each captioned with image, animal and video."""
    pad, caption_h, label_w, title_h = 6, 40, 110, 24
    cols = max(len(ids) for _, ids in rows)
    width = label_w + cols * (THUMB + pad) + pad
    height = title_h + len(rows) * (THUMB + caption_h + pad) + pad
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 6), title, fill="black")
    for r, (label, ids) in enumerate(rows):
        y = title_h + r * (THUMB + caption_h + pad)
        draw.text((pad, y + THUMB // 2), str(label), fill="black")
        for c, iid in enumerate(ids):
            x = label_w + c * (THUMB + pad)
            canvas.paste(thumbnail(images_dir, iid), (x, y))
            draw.text(
                (x, y + THUMB + 2),
                f"{iid}\n{info.at[iid, 'animal_id']}\n{info.at[iid, 'video_id']}",
                fill="black",
            )
    canvas.save(path, quality=90)


def thumbnail(images_dir, image_id):
    tile = Image.new("RGB", (THUMB, THUMB), (200, 200, 200))
    path = images_dir / f"{image_id}.jpg" if images_dir is not None else None
    if path is None or not path.exists():
        ImageDraw.Draw(tile).text((10, THUMB // 2), "no image", fill="black")
        return tile
    with Image.open(path) as im:
        small = ImageOps.contain(im.convert("RGB"), (THUMB, THUMB))
    tile.paste(small, ((THUMB - small.width) // 2, (THUMB - small.height) // 2))
    return tile
