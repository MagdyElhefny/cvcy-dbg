"""Stage: one verdict per claim in the vendor report -> claims.csv (columns: claim, verdict, evidence).

Verdicts: supported, contradicted, cannot be checked, or "pending (Step 4)" until the
farm evaluation exists. Every number in the evidence column is computed here from
embeddings/ and the vendor's files; "L27" etc. point to lines in kit/vendor/*.py.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from ..utils import resolve

CLAIMS = {
    "C01": "Recognises individual Holstein-Friesian cows from a single top-down image, without tags or collars",
    "C02": "Rank-1 identification accuracy on the held-out test set is 99.7%",
    "C03": "Verification equal error rate is 0.2%",
    "C04": "Model is a ResNet-50 embedding network trained with an ArcFace loss",
    "C05": "Trained on 3,061 images of 94 cows",
    "C06": "Each image is mapped to a 256-dimensional embedding",
    "C07": "Embeddings are L2-normalised, so similarity is cosine similarity",
    "C08": "Data split so that test animals are never seen during training",
    "C09": "The reported figures reflect performance on new cows",
    "C10": "Test set has 657 images of 94 animals",
    "C11": "New animals can be registered from a few images without retraining",
    "C12": "Recommended threshold 0.28 is the equal-error-rate point",
    "C13": "At the 0.28 threshold, false matches stay below 2%",
    "C14": "Robust to lighting changes, including outdoor pasture conditions",
    "C15": "Supports herds of up to 500 cows",
}


def run(ctx):
    path = ctx.out_dir / "claims.csv"
    if ctx.kit.source != "kit":
        rows = [(cid, "not checked (demo data)", "") for cid in CLAIMS]
        facts = {}
    else:
        facts = compute_facts(ctx)
        rows = verdicts(facts, ctx.cfg["vendor"])
        rows = settle_pending(rows, ctx.results, ctx.cfg["vendor"])
    table = pd.DataFrame(
        [
            {"claim": f"{cid} {CLAIMS[cid]}", "verdict": v, "evidence": e}
            for cid, v, e in rows
        ]
    )
    table.to_csv(path, index=False)
    print(
        "  "
        + ", ".join(f"{n} {v}" for v, n in table["verdict"].value_counts().items())
        + f" -> {path.name}"
    )
    return facts


def compute_facts(ctx):
    """Every number the verdicts rely on."""
    meta, emb = ctx.kit.meta, ctx.kit.emb
    vendor_dir = resolve(ctx.cfg["data"]["kit_dir"]) / "vendor"
    splits = pd.read_csv(vendor_dir / "splits.csv", dtype=str)
    txt_animals = set((vendor_dir / "train_animals.txt").read_text().split())

    # Attach each split image's row in our data (for its embedding) and its video.
    row_of_image = pd.Series(np.arange(len(meta)), index=meta["image_id"])
    splits["row"] = row_of_image.loc[splits["image_id"]].to_numpy()
    splits["video_id"] = meta["video_id"].to_numpy()[splits["row"]]
    train = splits[splits["split"] == "train"]
    test = splits[splits["split"] == "test"]

    f = {
        "split_table": {
            name: {
                "images": len(g),
                "animals": g["animal_id"].nunique(),
                "videos": g["video_id"].nunique(),
            }
            for name, g in splits.groupby("split")
        }
    }
    f["test_animals_in_train"] = len(set(test["animal_id"]) & set(train["animal_id"]))
    f["test_videos"] = test["video_id"].nunique()
    f["test_videos_in_train"] = len(set(test["video_id"]) & set(train["video_id"]))
    f["txt_animals"] = len(txt_animals)
    f["txt_animals_in_no_split"] = len(txt_animals - set(splits["animal_id"]))
    unseen = set(meta["animal_id"]) - txt_animals - set(splits["animal_id"])
    f["unseen_animals"] = len(unseen)
    f["unseen_images"] = int(meta["animal_id"].isin(unseen).sum())

    # Identification exactly as the vendor does it (evaluate.py L23-29):
    # each test image against ALL train images, nearest neighbour by cosine.
    g, t = emb[train["row"].to_numpy()], emb[test["row"].to_numpy()]
    g_animal, t_animal = train["animal_id"].to_numpy(), test["animal_id"].to_numpy()
    sims = t @ g.T
    correct = g_animal[sims.argmax(1)] == t_animal
    f["rank1"], f["rank1_correct"], f["rank1_queries"] = (
        correct.mean(),
        int(correct.sum()),
        len(correct),
    )

    # Same, but a query may not match gallery frames from its own video.
    same_video = (
        test["video_id"].to_numpy()[:, None] == train["video_id"].to_numpy()[None, :]
    )
    f["queries_with_own_video_in_gallery"] = int(same_video.any(1).sum())
    correct_nv = g_animal[np.where(same_video, -np.inf, sims).argmax(1)] == t_animal
    f["rank1_no_same_video"], f["rank1_no_same_video_correct"] = correct_nv.mean(), int(
        correct_nv.sum()
    )

    # Verification exactly as the vendor does it (evaluate.py L31-42): all pairs of test images.
    iu = np.triu_indices(len(test), k=1)
    scores = (t @ t.T)[iu]
    same_animal = (t_animal[:, None] == t_animal[None, :])[iu]
    t_video = test["video_id"].to_numpy()
    same_vid_pair = (t_video[:, None] == t_video[None, :])[iu]
    f["genuine_pairs"], f["impostor_pairs"] = int(same_animal.sum()), int(
        (~same_animal).sum()
    )
    f["eer"], f["eer_threshold"] = eer(scores, same_animal)
    f["genuine_pairs_same_video"] = int((same_animal & same_vid_pair).sum())
    keep = ~(same_animal & same_vid_pair)
    f["eer_no_same_video"], f["eer_threshold_no_same_video"] = eer(
        scores[keep], same_animal[keep]
    )

    impostor = scores[~same_animal]
    thr = ctx.cfg["vendor"]["threshold"]
    f["false_match_pairs_at_vendor_threshold"] = int((impostor >= thr).sum())
    f["false_match_rate_at_vendor_threshold"] = float((impostor >= thr).mean())

    norms = np.linalg.norm(emb, axis=1)
    f["embedding_dim"], f["norm_min"], f["norm_max"] = (
        emb.shape[1],
        norms.min(),
        norms.max(),
    )
    return f


def eer(scores, genuine):
    """Equal error rate and its threshold, the same way as the vendor (evaluate.py L35-42)."""
    fpr, tpr, thr = roc_curve(genuine, scores)
    i = np.nanargmin(np.abs(fpr - (1 - tpr)))
    return float((fpr[i] + 1 - tpr[i]) / 2), float(thr[i])


def verdicts(f, vendor):
    tr, te = f["split_table"]["train"], f["split_table"]["test"]
    leaked = f["test_animals_in_train"] > 0
    pending = "pending (Step 4)"
    rows = []

    rows.append(
        (
            "C01",
            pending,
            "Overall verdict from the farm evaluation on the "
            f"{f['unseen_animals']} animals the model never trained on.",
        )
    )

    ok = round(f["rank1"], 3) == vendor["rank1_accuracy"]
    rows.append(
        (
            "C02",
            "supported" if ok else "contradicted",
            f"Recomputed with the vendor's method: {f['rank1_correct']}/{f['rank1_queries']} = {f['rank1']:.4f}. But the gallery is all "
            f"{tr['images']} train images of the same animals (evaluate.py L23); "
            f"{f['queries_with_own_video_in_gallery']}/{f['rank1_queries']} queries have frames of their own video "
            f"in the gallery. Without them: {f['rank1_no_same_video_correct']}/{f['rank1_queries']} = "
            f"{f['rank1_no_same_video']:.4f}. Measures known cows, not new ones (see C08).",
        )
    )

    ok = round(f["eer"], 3) == vendor["eer"]
    rows.append(
        (
            "C03",
            "supported" if ok else "contradicted",
            f"Recomputed with the vendor's method: EER {f['eer']:.4f} over all {f['genuine_pairs']} genuine + {f['impostor_pairs']} "
            f"impostor pairs of test images (evaluate.py L31-36). {f['genuine_pairs_same_video']} genuine pairs "
            f"come from the same video; without them EER = {f['eer_no_same_video']:.4f}. Known animals only.",
        )
    )

    rows.append(
        (
            "C04",
            "supported",
            "model.py L10-11 ResNet-50, L20-31 ArcFace (margin 0.5, scale 30), used in train.py L63-64. "
            "model.pt is missing from the kit, so we cannot confirm embeddings/ came from this model.",
        )
    )

    ok = (
        tr["images"] == vendor["n_train_images"]
        and tr["animals"] == vendor["n_animals"]
    )
    rows.append(
        (
            "C05",
            "supported" if ok else "contradicted",
            f"splits.csv train split: {tr['images']} images, {tr['animals']} animals; train.py L56 trains "
            f"on it. train_animals.txt lists {f['txt_animals']}; prepare_data.py L20-21 drops "
            f"{f['txt_animals_in_no_split']} with < 10 images.",
        )
    )

    ok = f["embedding_dim"] == vendor["embedding_dim"]
    rows.append(
        (
            "C06",
            "supported" if ok else "contradicted",
            f"embeddings.npy has {f['embedding_dim']} dimensions; model.py L14 Linear(2048, 256).",
        )
    )

    ok = abs(f["norm_min"] - 1) < 1e-3 and abs(f["norm_max"] - 1) < 1e-3
    rows.append(
        (
            "C07",
            "supported" if ok else "contradicted",
            f"Embedding lengths between {f['norm_min']:.5f} and {f['norm_max']:.5f}; model.py L17 F.normalize; "
            "evaluate.py L28 compares by dot product = cosine.",
        )
    )

    rows.append(
        (
            "C08",
            "contradicted" if leaked else "supported",
            f"{f['test_animals_in_train']} of {te['animals']} test animals are also in train, and "
            f"{f['test_videos_in_train']} of {f['test_videos']} test videos. prepare_data.py L27-28 splits "
            "images with stratify=animal_id, which puts every animal in train, val and test.",
        )
    )

    rows.append(
        (
            "C09",
            "contradicted" if leaked else "supported",
            "Follows from C08: the test animals were all seen in training, and the gallery holds their "
            "training images (evaluate.py L23).",
        )
    )

    ok = (
        te["images"] == vendor["n_test_images"]
        and te["animals"] == vendor["n_test_animals"]
    )
    rows.append(
        (
            "C10",
            "supported" if ok else "contradicted",
            f"splits.csv test split: {te['images']} images, {te['animals']} animals.",
        )
    )

    rows.append(
        (
            "C11",
            pending,
            "No retraining is needed by design (gallery lookup, evaluate.py L23-28), but the vendor never "
            "registered a new animal from a few images: its gallery is all training images of known animals.",
        )
    )

    ok = round(f["eer_threshold"], 2) == vendor["threshold"]
    rows.append(
        (
            "C12",
            "supported" if ok else "contradicted",
            f"Recomputed with the vendor's method: EER point at {f['eer_threshold']:.4f}. It is chosen on the test pairs themselves "
            "(evaluate.py L36, L42), not on validation data, and on known animals.",
        )
    )

    rows.append(
        (
            "C13",
            pending,
            f"On the vendor's test pairs, {f['false_match_pairs_at_vendor_threshold']} of {f['impostor_pairs']} "
            f"impostor pairs ({f['false_match_rate_at_vendor_threshold']:.4%}) score >= {vendor['threshold']}: "
            "below 2%, but per pair of known animals. Per gate passage against a herd of new animals: Step 4.",
        )
    )

    rows.append(
        (
            "C14",
            "cannot be checked",
            "All images are indoor top-down barn footage (Cows2021); no outdoor or labelled lighting "
            "conditions. model.py L42 ColorJitter is training augmentation, not evidence.",
        )
    )

    rows.append(
        (
            "C15",
            pending,
            f"Vendor tested {te['animals']} known animals only. We have {f['unseen_animals']} unseen animals "
            f"({f['unseen_images']} images): herd-size curve in Step 4, anything beyond that is extrapolation.",
        )
    )
    return rows


def settle_pending(rows, results, vendor):
    """Replace the "pending (Step 4)" rows with verdicts from the evaluate and operating_point stages."""
    ev, op = results.get("evaluate"), results.get("operating_point")
    if not ev:
        return rows
    r1 = ev["closed_set_rank1_new_cows"]
    at = {int(k): v for k, v in ev["at_vendor_threshold"].items()}
    small, big = min(at), max(at)
    ex = ev["at_vendor_threshold_extrapolated"]
    far = max(int(k) for k in ex)
    ranges = {
        m: sorted(v[m] for v in ex[far].values())
        for m in ["wrong_cow", "unregistered_accepted"]
    }
    limit, thr = vendor["false_match_limit"], vendor["threshold"]
    rank1 = (
        f"{r1['rank1']:.4f} [{r1['lo']:.4f}, {r1['hi']:.4f}] over {r1['queries']} passages of "
        f"{r1['animals']} new cows (vendor's 0.997 was on cows it trained on)"
    )
    new = {
        "C01": (
            "supported",
            f"On cows the model never trained on, registered from 5 images: rank-1 {rank1}."
            + (
                " Recognition works, but less accurately than the report implies."
                if r1["rank1"] < vendor["rank1_accuracy"]
                else ""
            ),
        ),
        "C11": (
            "supported",
            f"New cows registered from 5 images with no retraining reach rank-1 {rank1}; "
            f"in a herd of {small} at {thr}: {at[small]['correct']:.1%} logged correctly.",
        ),
        "C13": (
            (
                "contradicted"
                if max(at[big]["wrong_cow"], at[small]["unregistered_accepted"]) > limit
                else "supported"
            ),
            f"Per gate passage on new cows at {thr}: registered cow logged as another "
            f"{at[small]['wrong_cow']:.1%} (herd {small}) to {at[big]['wrong_cow']:.1%} (herd {big}); "
            f"unregistered animals accepted {at[small]['unregistered_accepted']:.1%} to "
            f"{at[big]['unregistered_accepted']:.1%}. The vendor's figure is per pair of images of known cows (see C03).",
        ),
        "C15": (
            (
                "contradicted"
                if ranges["wrong_cow"][0] > limit
                or ranges["unregistered_accepted"][0] > limit
                else "cannot be checked"
            ),
            f"Only {r1['animals']} new cows exist, so herds above {big} cannot be measured. Formula range "
            f"(it brackets the measured herds {sorted(at)}): at {thr} and {far} cows, wrong cow "
            f"{ranges['wrong_cow'][0]:.1%}-{ranges['wrong_cow'][1]:.1%}, unregistered accepted "
            f"{ranges['unregistered_accepted'][0]:.1%}-{ranges['unregistered_accepted'][1]:.1%}.",
        ),
    }
    if op and far in op["extrapolated_at_final"]:
        b = op["extrapolated_at_final"][far]
        new["C15"] = (
            new["C15"][0],
            new["C15"][1] + f" At our threshold {op['threshold']:.3f}: wrong cow "
            f"{b['wrong_cow'][0]:.1%}-{b['wrong_cow'][1]:.1%}, unregistered accepted "
            f"{b['unregistered_accepted'][0]:.1%}-{b['unregistered_accepted'][1]:.1%}, unknown "
            f"{b['unknown'][0]:.1%}-{b['unknown'][1]:.1%}.",
        )
    return [(cid,) + new[cid] if cid in new else (cid, v, e) for cid, v, e in rows]
