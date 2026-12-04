"""Stage: problems in the data or labels -> data_issues.csv (columns: affected_ids, issue, evidence).

TODO (Step 3). Planned checks, each followed by looking at the flagged images:
  - near-identical images (cosine close to 1), especially with different animal ids
    or split across the vendor's train and test sets
  - images whose nearest neighbours mostly carry another animal id (possible wrong label)
  - pairs of animal ids whose average embeddings are very close (possibly one cow under two ids)
  - metadata problems, e.g. one animal in two videos at the same time
Label wrong -> data problem. Label right but the model is confused -> model failure.
"""
import pandas as pd

COLUMNS = ["affected_ids", "issue", "evidence"]


def run(ctx):
    issues = []  # each issue: {"affected_ids": ..., "issue": ..., "evidence": ...}
    path = ctx.out_dir / "data_issues.csv"
    pd.DataFrame(issues, columns=COLUMNS).to_csv(path, index=False)
    print(f"  {len(issues)} issues recorded (checks not written yet) -> {path.name}")
    return {"n_issues": len(issues), "status": "not implemented yet"}
