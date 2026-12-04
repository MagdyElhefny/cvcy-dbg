"""Stage: choose the threshold with a stated rule, and measure it on animals it was NOT chosen on.

Rule (config: operating_point): keep "registered cow logged as a different cow" <= max_wrong_cow_rate
and "unregistered animal logged as some cow" <= max_unknown_accepted_rate, then log as many
passages correctly as possible. If no threshold meets both limits, take the one closest to them.

Honest check, like the hidden one: split the usable animals into two random halves many times;
choose the threshold on one half, measure it on the other half. The spread over splits is
what the farm should expect from a threshold chosen on other cows.
The final threshold is chosen with the same rule on all usable animals.
"""

import numpy as np
import pandas as pd

from .evaluate import Pool, build_pool, extrapolate, simulate, threshold_grid


def run(ctx):
    op, ev = ctx.cfg["operating_point"], ctx.cfg["evaluation"]
    pool = build_pool(ctx)
    thresholds = threshold_grid(ev, ctx.cfg["vendor"]["threshold"])
    rng = ctx.rng("operating_point")
    H, half = op["herd_size"], len(pool.animals) // 2
    if H >= half:
        raise ValueError(
            f"operating_point.herd_size {H} must be below half the usable animals ({half})"
        )

    # 1. Choose on one half, measure on the other.
    rows = []
    for s in range(op["n_splits"]):
        perm = rng.permutation(pool.animals)
        tune, test = perm[:half], perm[half:]
        r_tune = point_rates(
            simulate(subset(pool, tune), H, op["n_repeats"], thresholds, rng)
        )
        i, met = choose(r_tune, op)
        r_test = point_rates(
            simulate(subset(pool, test), H, op["n_repeats"], thresholds, rng)
        )
        rows.append(
            {
                "split": s,
                "threshold": thresholds[i],
                "rule_met_on_tuning_half": met,
                **{k: r_test[k][i] for k in r_test},
                "rule_met_on_held_out_half": bool(
                    r_test["wrong_cow"][i] <= op["max_wrong_cow_rate"]
                    and r_test["unregistered_accepted"][i]
                    <= op["max_unknown_accepted_rate"]
                ),
            }
        )
    cv = pd.DataFrame(rows)
    cv.to_csv(
        ctx.out_dir / "operating_point_splits.csv", index=False, float_format="%.5f"
    )
    spread = {
        c: {
            "median": float(cv[c].median()),
            "p2.5": float(cv[c].quantile(0.025)),
            "p97.5": float(cv[c].quantile(0.975)),
        }
        for c in [
            "threshold",
            "correct",
            "wrong_cow",
            "unknown",
            "unregistered_accepted",
        ]
    }
    held = float(cv["rule_met_on_held_out_half"].mean())
    print(
        f"  {op['n_splits']} splits, herd {H}: chosen threshold median {spread['threshold']['median']:.3f} "
        f"[{spread['threshold']['p2.5']:.3f}, {spread['threshold']['p97.5']:.3f}]"
    )
    print(
        "  on the held-out half: "
        + ", ".join(
            f"{c} {spread[c]['median']:.3f} [{spread[c]['p2.5']:.3f}, {spread[c]['p97.5']:.3f}]"
            for c in ["correct", "wrong_cow", "unknown", "unregistered_accepted"]
        )
        + f"; rule met in {held:.0%} of splits"
    )

    # 2. Final threshold: same rule, all usable animals.
    r_all = point_rates(simulate(pool, H, ev["n_repeats"], thresholds, rng))
    i, met = choose(r_all, op)
    final = float(thresholds[i])
    print(
        f"  final threshold {final:.3f} (rule {'met' if met else 'NOT met: closest threshold'}) for a herd of {H}"
    )

    # 3. The same threshold for other herd sizes, and what the rule would pick there.
    by_size = {}
    for n in ev["herd_sizes"]:
        r = point_rates(simulate(pool, n, ev["n_repeats"], thresholds, rng))
        j, ok = choose(r, op)
        by_size[n] = {
            "at_final": {k: float(r[k][i]) for k in r},
            "rule_threshold": float(thresholds[j]),
            "rule_met": ok,
        }
        a = by_size[n]["at_final"]
        print(
            f"  herd {n:>3} at {final:.3f}: correct {a['correct']:.3f}, wrong cow {a['wrong_cow']:.3f}, "
            f"unknown {a['unknown']:.3f}, unregistered accepted {a['unregistered_accepted']:.3f}"
            f" | rule alone would pick {thresholds[j]:.3f}"
        )
    extra = extrapolate(
        pool, np.array([final]), ev["extrapolate_sizes"], ev["unknown_visit_rate"]
    )
    beyond = {}
    for n, g in extra.groupby("herd_size"):
        beyond[int(n)] = {
            k: [float(g[k].min()), float(g[k].max())]
            for k in ["correct", "wrong_cow", "unknown", "unregistered_accepted"]
        }
        b = beyond[int(n)]
        print(
            f"  formula, herd {n:>3} at {final:.3f}: wrong cow {b['wrong_cow'][0]:.3f}-{b['wrong_cow'][1]:.3f}, "
            f"unregistered accepted {b['unregistered_accepted'][0]:.3f}-{b['unregistered_accepted'][1]:.3f}, "
            f"unknown {b['unknown'][0]:.3f}-{b['unknown'][1]:.3f}"
        )

    return {
        "threshold": final,
        "rule_met": met,
        "herd_size": H,
        "rule": op,
        "held_out_spread": spread,
        "share_of_splits_meeting_rule_on_held_out": held,
        "by_herd_size": by_size,
        "extrapolated_at_final": beyond,
    }


def subset(pool, animals):
    keep = np.isin(pool.p_animal, animals)
    return Pool(
        np.array(sorted(animals)),
        {a: pool.template[a] for a in animals},
        pool.p_emb[keep],
        pool.p_animal[keep],
        pool.p_enrol[keep],
        pool.stats,
    )


def point_rates(c):
    n, v = max(c["reg_n"].sum(), 1), max(c["vis_n"].sum(), 1)
    correct, wrong = c["reg_correct"].sum(0) / n, c["reg_wrong"].sum(0) / n
    return {
        "correct": correct,
        "wrong_cow": wrong,
        "unknown": np.clip(1 - correct - wrong, 0, 1),
        "unregistered_accepted": c["vis_accept"].sum(0) / v,
    }


def choose(r, op):
    """Index of the threshold the rule picks, and whether the rule could be met at all."""
    w, u = op["max_wrong_cow_rate"], op["max_unknown_accepted_rate"]
    ok = (r["wrong_cow"] <= w) & (r["unregistered_accepted"] <= u)
    if ok.any():
        return int(np.flatnonzero(ok)[np.argmax(r["correct"][ok])]), True
    excess = np.maximum(r["wrong_cow"] / w, r["unregistered_accepted"] / u)
    return int(np.argmin(excess)), False
