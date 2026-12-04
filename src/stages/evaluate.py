"""Stage: what the farm will experience, measured on animals the model never trained on.

Setting (config: evaluation):
  - Usable animals: never trained on by the vendor, minus exclusions, with the merges found in Step 3.
  - A gate passage = all images of one cow in one video, averaged (passage: video),
    or every image on its own (passage: image).
  - A registered cow is enrolled from its EARLIEST enroll_images images, averaged into one
    template. Videos used for enrolment are never used as queries for that cow.
  - Random herds of each size are drawn; every other usable animal acts as an unregistered visitor.
  - At a threshold t, a passage is logged as the best-matching registered cow if its
    similarity >= t, otherwise it is reported as "unknown".
Outcomes: registered cow -> correct / wrong cow / unknown; visitor -> accepted (a wrong log) / rejected.
Intervals: bootstrap over animals (all passages of one cow move together).
Beyond the measured herd sizes: a formula built from the measured impostor scores, assuming
impostors are independent, and checked against the measured herd sizes.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..utils import resolve

COLOURS = [
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
]
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"


@dataclass
class Pool:
    animals: np.ndarray  # usable animal ids
    template: dict  # animal id -> unit-length enrolment template
    p_emb: np.ndarray  # one row per passage, unit length
    p_animal: np.ndarray  # animal of each passage
    p_enrol: np.ndarray  # True if the passage's video was used to enrol its animal
    stats: dict


def run(ctx):
    ev = ctx.cfg["evaluation"]
    vendor_thr = ctx.cfg["vendor"]["threshold"]
    u = ev["unknown_visit_rate"]
    pool = build_pool(ctx)
    thresholds = threshold_grid(ev, vendor_thr)
    at = int(np.flatnonzero(np.isclose(thresholds, vendor_thr))[0])
    rng = ctx.rng("evaluate")
    print(
        f"  {len(pool.animals)} usable animals, {len(pool.p_emb)} passages "
        f"({pool.stats['animals_without_queries']} animals have no passage left after enrolment)"
    )

    # Closed set, like the vendor's rank-1 but on new cows: every usable cow registered.
    rank1 = closed_set_rank1(pool, ev, rng)
    print(
        f"  rank-1 on new cows (all {len(pool.animals)} registered, no threshold): "
        f"{rank1['rank1']:.4f} [{rank1['lo']:.4f}, {rank1['hi']:.4f}]  (vendor: 0.997 on cows it trained on)"
    )

    # Open set, random herds of each size.
    tables, at_vendor = [], {}
    for n in ev["herd_sizes"]:
        if n >= len(pool.animals):
            raise ValueError(
                f"herd size {n} needs more than {n} usable animals; there are {len(pool.animals)}"
            )
        counts = simulate(pool, n, ev["n_repeats"], thresholds, rng)
        table = rates_with_intervals(counts, thresholds, ev, rng)
        table.insert(0, "herd_size", n)
        tables.append(table)
        row = table.iloc[at]
        at_vendor[n] = {
            k: float(row[k])
            for k in table.columns
            if k not in ("herd_size", "threshold")
        }
        print(
            f"  herd {n:>3} at {vendor_thr}: correct {row['correct']:.3f}, wrong cow {row['wrong_cow']:.3f} "
            f"[{row['wrong_cow_lo']:.3f}, {row['wrong_cow_hi']:.3f}], unknown {row['unknown']:.3f}, "
            f"unregistered accepted {row['unregistered_accepted']:.3f}"
        )
    curves = pd.concat(tables, ignore_index=True)
    curves.to_csv(ctx.out_dir / "eval_curves.csv", index=False, float_format="%.5f")

    # Larger herds than the data allows: formula, checked against the measured sizes.
    sizes = sorted(set(ev["herd_sizes"]) | set(ev["extrapolate_sizes"]))
    extra = extrapolate(pool, thresholds, sizes, u)
    extra.to_csv(
        ctx.out_dir / "eval_extrapolation.csv", index=False, float_format="%.5f"
    )
    check = formula_check(curves, extra, vendor_thr, ev["herd_sizes"])
    for c in check:
        print(
            f"  check at {vendor_thr}, herd {c['herd_size']}: wrong cow measured {c['wrong_cow_measured']:.3f} "
            f"vs formulas {c['wrong_cow_per_passage']:.3f} / {c['wrong_cow_pooled']:.3f}; unregistered measured "
            f"{c['unregistered_accepted_measured']:.3f} vs {c['unregistered_accepted_per_passage']:.3f} / "
            f"{c['unregistered_accepted_pooled']:.3f}  (per passage / pooled)"
        )
    at_vendor_extrapolated = {}
    for _, r in extra[np.isclose(extra["threshold"], vendor_thr)].iterrows():
        at_vendor_extrapolated.setdefault(int(r["herd_size"]), {})[r["method"]] = {
            k: float(r[k])
            for k in [
                "correct",
                "wrong_cow",
                "unknown",
                "unregistered_accepted",
                "wrong_log_share",
            ]
        }
    for n in ev["extrapolate_sizes"]:
        e = at_vendor_extrapolated[n]
        lo_w, hi_w = sorted([e["per_passage"]["wrong_cow"], e["pooled"]["wrong_cow"]])
        lo_u, hi_u = sorted(
            [
                e["per_passage"]["unregistered_accepted"],
                e["pooled"]["unregistered_accepted"],
            ]
        )
        print(
            f"  formula, herd {n:>3} at {vendor_thr}: wrong cow {lo_w:.3f}-{hi_w:.3f}, "
            f"unregistered accepted {lo_u:.3f}-{hi_u:.3f}"
        )

    figures = ctx.out_dir / "figures"
    figures.mkdir(exist_ok=True)
    plot_thresholds(curves, vendor_thr, figures / "rates_vs_threshold.png")
    plot_herd_sizes(curves, extra, vendor_thr, figures / "rates_vs_herd_size.png")

    return {
        "pool": pool.stats,
        "closed_set_rank1_new_cows": rank1,
        "at_vendor_threshold": at_vendor,
        "at_vendor_threshold_extrapolated": at_vendor_extrapolated,
        "formula_check": check,
    }


# ---------- data ----------


def build_pool(ctx):
    ev = ctx.cfg["evaluation"]
    meta, emb = ctx.kit.meta.copy(), ctx.kit.emb
    merge = ev["merge_animals"] or {}
    meta["animal"] = meta["animal_id"].replace(merge)

    excluded = set(ev["exclude_animals"] or [])
    if ev["exclude_animals_file"]:
        excluded |= set(
            resolve(ev["exclude_animals_file"]).read_text(encoding="utf-8").split()
        )
    excluded = {
        merge.get(a, a) for a in excluded
    }  # an excluded id excludes its merged cow
    meta = meta[~meta["animal"].isin(excluded)]

    if ev["passage"] not in ("video", "image"):
        raise ValueError("evaluation.passage must be 'video' or 'image'")
    k = ev["enroll_images"]
    template, p_emb, p_animal, p_enrol = {}, [], [], []
    no_queries = 0
    for animal, rows in meta.groupby("animal", sort=True):
        rows = rows.sort_values(["timestamp", "image_id"])
        enrol = rows.iloc[:k]
        template[animal] = unit(emb[enrol.index].mean(0))
        enrol_videos = set(enrol["video_id"])
        keys = rows["video_id"] if ev["passage"] == "video" else rows["image_id"]
        n_queries = 0
        for _, g in rows.groupby(keys, sort=True):
            p_emb.append(unit(emb[g.index].mean(0)))
            p_animal.append(animal)
            in_enrol = bool(set(g["video_id"]) & enrol_videos)
            p_enrol.append(in_enrol)
            n_queries += not in_enrol
        no_queries += n_queries == 0

    p_animal, p_enrol = np.array(p_animal), np.array(p_enrol)
    stats = {
        "animals": len(template),
        "images": len(meta),
        "passages": len(p_animal),
        "query_passages_when_registered": int((~p_enrol).sum()),
        "animals_without_queries": int(no_queries),
        "excluded_ids": len(excluded),
        "merged": merge,
        "passage": ev["passage"],
        "enroll_images": k,
    }
    return Pool(
        np.array(sorted(template)), template, np.vstack(p_emb), p_animal, p_enrol, stats
    )


def unit(v):
    return v / np.linalg.norm(v)


def threshold_grid(ev, vendor_thr):
    g = ev["threshold_grid"]
    grid = np.round(np.arange(g["start"], g["stop"] + g["step"] / 2, g["step"]), 6)
    return np.unique(np.append(grid, vendor_thr))


# ---------- measurement ----------


def simulate(pool, herd_size, repeats, thresholds, rng):
    """Per-animal counts over many random herds (rows = animals, columns = thresholds)."""
    animals = pool.animals
    row_of = {a: i for i, a in enumerate(animals)}
    p_row = np.array([row_of[a] for a in pool.p_animal])
    A, T = len(animals), len(thresholds)
    c = {
        "reg_n": np.zeros(A),
        "reg_correct": np.zeros((A, T)),
        "reg_wrong": np.zeros((A, T)),
        "vis_n": np.zeros(A),
        "vis_accept": np.zeros((A, T)),
    }
    for _ in range(repeats):
        herd = rng.choice(animals, herd_size, replace=False)
        gallery = np.stack([pool.template[a] for a in herd])
        registered = np.isin(pool.p_animal, herd)

        q = registered & ~pool.p_enrol  # registered cows' later passages
        sims = pool.p_emb[q] @ gallery.T
        logged_as = herd[sims.argmax(1)]
        accepted = sims.max(1)[:, None] >= thresholds[None, :]
        right = (logged_as == pool.p_animal[q])[:, None]
        onehot = np.eye(A)[p_row[q]].T  # animals x passages
        c["reg_n"] += onehot.sum(1)
        c["reg_correct"] += onehot @ (accepted & right)
        c["reg_wrong"] += onehot @ (accepted & ~right)

        v = ~registered  # visitors: all their passages
        best = (pool.p_emb[v] @ gallery.T).max(1)
        onehot = np.eye(A)[p_row[v]].T
        c["vis_n"] += onehot.sum(1)
        c["vis_accept"] += onehot @ (best[:, None] >= thresholds[None, :])
    return c


def rates_with_intervals(c, thresholds, ev, rng):
    """Rates per threshold with bootstrap intervals: resample animals, keep each cow's passages together."""
    A, B, u = len(c["reg_n"]), ev["bootstrap"], ev["unknown_visit_rate"]
    alpha = (1 - ev["ci_level"]) / 2 * 100
    W = np.stack(
        [np.bincount(rng.integers(0, A, A), minlength=A) for _ in range(B)]
    )  # B x animals

    def point_and_boot(num, den):
        point = num.sum(0) / max(den.sum(), 1)
        boot = (W @ num) / np.maximum(W @ den, 1)[:, None]
        return point, boot

    out = {"threshold": thresholds}
    correct, b_correct = point_and_boot(c["reg_correct"], c["reg_n"])
    wrong, b_wrong = point_and_boot(c["reg_wrong"], c["reg_n"])
    unreg, b_unreg = point_and_boot(c["vis_accept"], c["vis_n"])
    series = {
        "correct": (correct, b_correct),
        "wrong_cow": (wrong, b_wrong),
        "unknown": (
            np.clip(1 - correct - wrong, 0, 1),
            np.clip(1 - b_correct - b_wrong, 0, 1),
        ),
        "unregistered_accepted": (unreg, b_unreg),
        "wrong_log_share": (
            (1 - u) * wrong + u * unreg,
            (1 - u) * b_wrong + u * b_unreg,
        ),
    }
    for name, (point, boot) in series.items():
        out[name] = point
        out[name + "_lo"], out[name + "_hi"] = np.percentile(
            boot, [alpha, 100 - alpha], axis=0
        )
    return pd.DataFrame(out)


def closed_set_rank1(pool, ev, rng):
    """Every usable cow registered; nearest template wins (no threshold)."""
    gallery = np.stack([pool.template[a] for a in pool.animals])
    q = ~pool.p_enrol
    right = pool.animals[(pool.p_emb[q] @ gallery.T).argmax(1)] == pool.p_animal[q]
    per_animal = (
        pd.DataFrame({"a": pool.p_animal[q], "r": right})
        .groupby("a")["r"]
        .agg(["sum", "count"])
    )
    W = np.stack(
        [
            np.bincount(
                rng.integers(0, len(per_animal), len(per_animal)),
                minlength=len(per_animal),
            )
            for _ in range(ev["bootstrap"])
        ]
    )
    boot = (W @ per_animal["sum"].to_numpy()) / (W @ per_animal["count"].to_numpy())
    alpha = (1 - ev["ci_level"]) / 2 * 100
    lo, hi = np.percentile(boot, [alpha, 100 - alpha])
    return {
        "rank1": float(right.mean()),
        "lo": float(lo),
        "hi": float(hi),
        "queries": int(q.sum()),
        "animals": int(len(per_animal)),
        "registered": len(pool.animals),
    }


# ---------- beyond the data ----------


def extrapolate(pool, thresholds, sizes, u):
    """Expected rates for any herd size from measured scores. Two formulas give a range:

    For a passage with genuine score g and p(x) = share of impostor templates scoring >= x:
      correct = [g >= t] * (1 - p(g))^(N-1)     wrong cow = 1 - (1 - p(max(g, t)))^(N-1)
      unregistered visitor accepted = 1 - (1 - p(t))^N
    "pooled":      p(x) from all impostor scores together (every cow equally likely to have look-alikes)
    "per_passage": p(x) from each passage's own impostor scores (look-alikes stay with the cows that have them)
    Both assume impostors are independent; formula_check compares them with the measured herds.
    """
    gallery = np.stack([pool.template[a] for a in pool.animals])
    q = ~pool.p_enrol
    sims = pool.p_emb[q] @ gallery.T
    own = pool.animals[None, :] == pool.p_animal[q][:, None]
    genuine = sims[own]  # one per passage, in passage order
    rows_imp = np.sort(sims[~own].reshape(len(genuine), -1), axis=1)
    pooled_imp = np.sort(rows_imp.ravel())

    def p_pooled(x):  # x: any shape
        return 1 - np.searchsorted(pooled_imp, x, side="left") / len(pooled_imp)

    def p_per_passage(x):  # x: passages x thresholds
        n_imp = rows_imp.shape[1]
        return (
            1
            - np.stack(
                [np.searchsorted(rows_imp[i], x[i], side="left") for i in range(len(x))]
            )
            / n_imp
        )

    g = genuine[:, None]
    t = np.broadcast_to(thresholds[None, :], (len(genuine), len(thresholds)))
    gt = np.maximum(g, t)
    out = []
    for method, p in [("pooled", p_pooled), ("per_passage", p_per_passage)]:
        p_g = p(np.broadcast_to(g, t.shape))
        p_gt, p_t = p(gt), p(t)
        for n in sizes:
            correct = ((g >= t) * (1 - p_g) ** (n - 1)).mean(0)
            wrong = (1 - (1 - p_gt) ** (n - 1)).mean(0)
            unreg = (1 - (1 - p_t) ** n).mean(0)
            out.append(
                pd.DataFrame(
                    {
                        "method": method,
                        "herd_size": n,
                        "threshold": thresholds,
                        "correct": correct,
                        "wrong_cow": wrong,
                        "unknown": np.clip(1 - correct - wrong, 0, 1),
                        "unregistered_accepted": unreg,
                        "wrong_log_share": (1 - u) * wrong + u * unreg,
                    }
                )
            )
    return pd.concat(out, ignore_index=True)


def formula_check(curves, extra, thr, sizes):
    """Measured herds vs both formulas at one threshold."""
    out = []
    for n in sizes:
        m = curves[
            (curves["herd_size"] == n) & np.isclose(curves["threshold"], thr)
        ].iloc[0]
        row = {
            "herd_size": n,
            "wrong_cow_measured": float(m["wrong_cow"]),
            "unregistered_accepted_measured": float(m["unregistered_accepted"]),
        }
        for method in ("pooled", "per_passage"):
            f = extra[
                (extra["method"] == method)
                & (extra["herd_size"] == n)
                & np.isclose(extra["threshold"], thr)
            ].iloc[0]
            row[f"wrong_cow_{method}"] = float(f["wrong_cow"])
            row[f"unregistered_accepted_{method}"] = float(f["unregistered_accepted"])
        out.append(row)
    return out


# ---------- figures ----------


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_thresholds(curves, vendor_thr, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        ("correct", "Registered cow logged correctly"),
        ("wrong_cow", "Registered cow logged as a DIFFERENT cow"),
        ("unregistered_accepted", "Unregistered animal logged as some cow"),
    ]
    sizes = sorted(curves["herd_size"].unique())
    fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
    for ax, (col, title) in zip(axes, panels):
        _style(ax)
        for i, n in enumerate(sizes):
            d = curves[curves["herd_size"] == n]
            colour = COLOURS[i % len(COLOURS)]
            ax.fill_between(
                d["threshold"],
                100 * d[col + "_lo"],
                100 * d[col + "_hi"],
                color=colour,
                alpha=0.15,
                lw=0,
            )
            ax.plot(
                d["threshold"], 100 * d[col], color=colour, lw=2, label=f"herd of {n}"
            )
        ax.axvline(vendor_thr, color=INK2, lw=1, ls="--")
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        ax.set_ylabel("% of passages", color=INK2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left", labelcolor=INK)
    axes[-1].set_xlabel("Similarity threshold", color=INK2, fontsize=9)
    fig.suptitle(
               f"Animals the model never trained on\n(shaded: 95% interval; dashed line: vendor threshold {vendor_thr})",
        color=INK,
        fontsize=12,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_herd_sizes(curves, extra, vendor_thr, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    _style(ax)
    m = curves[np.isclose(curves["threshold"], vendor_thr)]
    at = extra[np.isclose(extra["threshold"], vendor_thr)]
    lo = (
        at.groupby("herd_size")[["wrong_cow", "unregistered_accepted"]]
        .min()
        .reset_index()
    )
    hi = (
        at.groupby("herd_size")[["wrong_cow", "unregistered_accepted"]]
        .max()
        .reset_index()
    )
    f = hi
    for i, (col, label) in enumerate(
        [
            ("wrong_cow", "registered cow logged as a different cow"),
            ("unregistered_accepted", "unregistered animal logged as some cow"),
        ]
    ):
        colour = COLOURS[i]
        ax.fill_between(
            lo["herd_size"],
            100 * lo[col],
            100 * hi[col],
            color=colour,
            alpha=0.18,
            lw=0,
        )
        ax.plot(lo["herd_size"], 100 * lo[col], color=colour, lw=1.2, ls="--")
        ax.plot(hi["herd_size"], 100 * hi[col], color=colour, lw=1.2, ls="--")
        ax.errorbar(
            m["herd_size"],
            100 * m[col],
            yerr=[100 * (m[col] - m[col + "_lo"]), 100 * (m[col + "_hi"] - m[col])],
            fmt="o",
            ms=8,
            color=colour,
            mec="white",
            mew=2,
            capsize=3,
            label=label,
        )
        x_end = lo["herd_size"].iloc[-1]
        ax.text(
            x_end * 1.05,
            100 * (lo[col].iloc[-1] + hi[col].iloc[-1]) / 2,
            f"{100 * lo[col].iloc[-1]:.0f}-{100 * hi[col].iloc[-1]:.0f}%",
            color=INK,
            fontsize=9,
            va="center",
        )
    ax.set_xscale("log")
    ax.set_xticks(sorted(set(f["herd_size"])))
    ax.set_xticklabels([str(int(x)) for x in sorted(set(f["herd_size"]))])
    ax.set_xlabel(
        "Registered herd size (dots: measured, 95% interval; band: range of two formulas)",
        color=INK2,
        fontsize=9,
    )
    ax.set_ylabel("% of passages", color=INK2, fontsize=9)
    ax.set_title(
        f"At the vendor's threshold {vendor_thr}: errors grow with the herd",
        loc="left",
        color=INK,
        fontsize=12,
    )
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
