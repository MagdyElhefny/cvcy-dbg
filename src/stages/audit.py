"""Stage: one verdict per claim in the vendor report -> claims.csv (columns: claim, verdict, evidence).

Allowed verdicts: supported, contradicted, cannot be checked.
Until a claim is checked, its evidence column holds the plan for checking it.
"""
import pandas as pd

# Every claim in the vendor report, in report order. (id, claim, how we will check it)
CLAIMS = [
    ("C01", "Recognises individual Holstein-Friesian cows from a single top-down image, without tags or collars",
     "Overall verdict from the farm evaluation on animals the model never trained on (evaluate stage)"),
    ("C02", "Rank-1 identification accuracy on the held-out test set is 99.7%",
     "Re-run the vendor's evaluation from embeddings/; check how gallery and queries were built "
     "(query removed from gallery? frames of the same video on both sides?)"),
    ("C03", "Verification equal error rate is 0.2%",
     "Recompute; check which pairs were scored (self-pairs, same-video pairs)"),
    ("C04", "Model is a ResNet-50 embedding network trained with an ArcFace loss",
     "Read the vendor's training code and the layers in model.pt"),
    ("C05", "Trained on 3,061 images of 94 cows",
     "Count images and animals in the vendor's training split (data-preparation code)"),
    ("C06", "Each image is mapped to a 256-dimensional embedding",
     "Embedding shape (checks stage) and vendor/embed.py"),
    ("C07", "Embeddings are L2-normalised, so similarity is cosine similarity",
     "Embedding norms (checks stage) and the similarity function in the vendor's evaluation code"),
    ("C08", "Data split so that test animals are never seen during training",
     "Compare animal ids in the vendor's training and test splits"),
    ("C09", "The reported figures reflect performance on new cows",
     "Follows from C08 and from how the test gallery was built"),
    ("C10", "Test set has 657 images of 94 animals",
     "Count from the vendor's split and evaluation output"),
    ("C11", "New animals can be registered from a few images without retraining",
     "Register unseen animals from k images and measure identification (evaluate stage)"),
    ("C12", "Recommended threshold 0.28 is the equal-error-rate point",
     "Recompute the EER threshold; check which data it was chosen on"),
    ("C13", "At the 0.28 threshold, false matches stay below 2%",
     "Measure false matches at 0.28 per comparison and per gate passage, on unseen animals"),
    ("C14", "Robust to lighting changes, including outdoor pasture conditions",
     "Check whether the data contains any outdoor or varied-lighting images"),
    ("C15", "Supports herds of up to 500 cows",
     "Herd-size curve from the evaluate stage; check how far the available animals allow us to go"),
]


def run(ctx):
    rows = [{"claim": f"{cid} {text}", "verdict": "not checked yet", "evidence": f"PLAN: {plan}"}
            for cid, text, plan in CLAIMS]
    path = ctx.out_dir / "claims.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    checked = sum(r["verdict"] != "not checked yet" for r in rows)
    print(f"  {checked}/{len(rows)} claims checked -> {path.name}")
    return {"n_claims": len(rows), "n_checked": checked}
