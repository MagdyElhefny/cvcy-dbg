"""Stage: measure what the farm will experience.

Done so far: split animals into folds, so no animal is ever in two folds.
TODO (Step 4), per fold:
  - register some animals from cfg.evaluation.enroll_images photos taken from their earliest videos
  - keep other animals out of the herd to act as unregistered visitors
  - query with passages from later videos
  - for each threshold: correct log, wrong cow logged, "unknown", unregistered animal accepted
  - repeat for each herd size in cfg.evaluation.herd_sizes
  - intervals by bootstrapping over animals (not images: photos of one cow are not independent)
"""
import pandas as pd

from ..utils import resolve


def run(ctx):
    ev = ctx.cfg["evaluation"]
    rng = ctx.rng("evaluate")
    animals = sorted(ctx.kit.meta["animal_id"].unique())

    # Animals the vendor trained on must not be used: their scores are over-optimistic.
    excluded = set()
    if ev["exclude_animals_file"]:
        lines = resolve(ev["exclude_animals_file"]).read_text(encoding="utf-8").split()
        excluded = set(lines)
    usable = [a for a in animals if a not in excluded]

    folds = make_animal_folds(usable, ev["n_folds"], rng)
    path = ctx.out_dir / "folds.csv"
    folds.to_csv(path, index=False)

    sizes = folds.groupby("fold").size().to_dict()
    print(f"  {len(usable)} usable animals ({len(excluded)} excluded) in {ev['n_folds']} folds: {sizes}")
    return {
        "n_animals_usable": len(usable),
        "n_animals_excluded": len(excluded),
        "animals_per_fold": sizes,
        "status": "folds only; farm metrics not implemented yet",
    }


def make_animal_folds(animal_ids, n_folds, rng):
    """Shuffle animals with the stage's seeded generator and deal them into folds."""
    shuffled = rng.permutation(animal_ids)
    return pd.DataFrame({"animal_id": shuffled, "fold": [i % n_folds for i in range(len(shuffled))]})
