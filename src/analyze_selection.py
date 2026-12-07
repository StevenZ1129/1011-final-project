"""
Summarise the selection grid (outputs/selection/dev by default).

1. Performance on D: mean +/- std over seeds; paired difference vs random
   (same seed, same budget).
2. Reference-window sensitivity: spread of D-MSE and subset overlap BETWEEN
   equal-sized 2017 quarter windows vs WITHIN a window (bootstrap resamples of its
   trading days). Window sensitivity beyond sampling noise <=> between > within.
3. Coverage / redundancy of selected subsets: |y|, volatility, symbol concentration,
   year mix, news share.
"""

import argparse
import itertools
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from price_features import ROOT  # noqa: E402

Q = ["R_Q1", "R_Q2", "R_Q3", "R_Q4"]


def jaccard(a, b):
    return len(np.intersect1d(a, b, assume_unique=True)) / len(np.union1d(a, b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(ROOT, "outputs", "selection", "dev"))
    args = ap.parse_args()
    d = args.dir
    pd.set_option("display.width", 220, "display.max_columns", 30)
    runs = pd.read_csv(os.path.join(d, "runs.csv"))
    base = pd.read_csv(os.path.join(d, "baselines.csv"))
    seeds = sorted(runs["seed"].unique())
    runs["is_boot"] = runs["reference"].str.contains("boot")
    main_runs = runs[~runs["is_boot"]]

    # ------------------------------------------------------------- 1. performance
    print("=== Baselines on D (2018), target = market-adjusted next-day return, % ===")
    print(base.drop(columns="monthly_MSE").round(5).to_string(index=False))

    metrics = ["MSE", "MAE", "IC", "worst_month_MSE", "MSE_news_days"]
    g = main_runs.groupby(["method", "budget", "reference"], sort=False)[metrics]
    perf = g.mean().round(4).astype(str) + " ± " + g.std().round(4).astype(str)
    print(f"\n=== MLP runs on D: mean ± std over {len(seeds)} seeds ===")
    print(perf.to_string())

    rnd = main_runs[main_runs["method"] == "random"].set_index(["seed", "budget"])
    gl = main_runs[main_runs["method"] == "glister"].copy()
    for m in ["MSE", "worst_month_MSE", "IC"]:
        gl[f"d_{m}"] = gl[m].to_numpy() - rnd.loc[list(zip(gl["seed"], gl["budget"])), m].to_numpy()
    pg = gl.groupby(["budget", "reference"])
    paired = pd.DataFrame({
        "dMSE_vs_random": pg["d_MSE"].mean(),
        "se": pg["d_MSE"].std() / np.sqrt(len(seeds)),
        "seeds_better_than_random": pg["d_MSE"].apply(lambda s: int((s < 0).sum())),
        "d_worst_month": pg["d_worst_month_MSE"].mean(),
        "dIC_vs_random": pg["d_IC"].mean(),
    })
    print("\n=== GLISTER minus random (paired by seed; negative MSE = better) ===")
    print(paired.round(4).to_string())
    paired.to_csv(os.path.join(d, "summary_paired_vs_random.csv"))

    # ---------------------------------------------------- 2. window sensitivity
    mid = sorted(runs.loc[runs["is_boot"], "budget"].unique())[0]
    b = runs[(runs["method"] == "glister") & (runs["budget"] == mid)].copy()
    b["window"] = b["reference"].str[:4]
    sens = []
    for s in seeds:
        bs = b[b["seed"] == s]
        quarters = bs[bs["reference"].isin(Q)].set_index("window")["MSE"]
        within = bs[bs["window"].isin(Q)].groupby("window")["MSE"].std()
        sens.append({"seed": s, "between_window_std": quarters.std(),
                     "within_window_std": within.mean()})
    sens = pd.DataFrame(sens)

    subs = {}
    for s in seeds:
        z = np.load(os.path.join(d, f"subsets_seed{s}.npz"))
        subs.update({k: z[k] for k in z.files})
    key = lambda ref, s, budget=mid: f"glister|{budget}|{ref}|{s}"
    ov_between, ov_within, ov_seeds, ov_random = [], [], [], []
    for s in seeds:
        for a, c in itertools.combinations(Q, 2):
            ov_between.append(jaccard(subs[key(a, s)], subs[key(c, s)]))
        for q in Q:
            for bk in [k for k in subs if k.startswith(f"glister|{mid}|{q}_boot") and k.endswith(f"|{s}")]:
                ov_within.append(jaccard(subs[key(q, s)], subs[bk]))
    for q in Q:
        for s1, s2 in itertools.combinations(seeds, 2):
            ov_seeds.append(jaccard(subs[key(q, s1)], subs[key(q, s2)]))
    for s1, s2 in itertools.combinations(seeds, 2):
        ov_random.append(jaccard(subs[f"random|{mid}|-|{s1}"], subs[f"random|{mid}|-|{s2}"]))

    print(f"\n=== Reference-window sensitivity (GLISTER, budget {mid}) ===")
    print(f"D-MSE std between quarter windows : {sens['between_window_std'].mean():.4f}")
    print(f"D-MSE std within a window (boot)  : {sens['within_window_std'].mean():.4f}")
    print(f"Jaccard  between windows (same seed)      : {np.mean(ov_between):.3f}")
    print(f"Jaccard  window vs its bootstrap resample : {np.mean(ov_within):.3f}")
    print(f"Jaccard  same window, different seeds     : {np.mean(ov_seeds):.3f}")
    print(f"Jaccard  two random subsets (chance level): {np.mean(ov_random):.3f}")
    pd.DataFrame({"between_windows": [np.mean(ov_between)], "within_window_boot": [np.mean(ov_within)],
                  "same_window_diff_seeds": [np.mean(ov_seeds)], "random_vs_random": [np.mean(ov_random)],
                  "mse_std_between": [sens['between_window_std'].mean()],
                  "mse_std_within": [sens['within_window_std'].mean()]}) \
        .to_csv(os.path.join(d, "summary_window_sensitivity.csv"), index=False)

    # ----------------------------------------------------------- 3. coverage
    cov_cols = ["mean_abs_y", "mean_vol20", "top20_symbol_share", "symbol_hhi", "sector_hhi",
                "news_share"] + [f"share_{y}" for y in range(2012, 2017)]
    cov = main_runs.groupby(["method", "budget", "reference"], sort=False)[cov_cols].mean()
    print("\n=== Coverage of selected training subsets (mean over seeds) ===")
    print(cov.round(4).to_string())
    cov.to_csv(os.path.join(d, "summary_coverage.csv"))

    # ------------------------------------------------------------- figures
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    full = main_runs[main_runs["method"] == "full"]["MSE"]
    zero = base.set_index("method").loc["zero", "MSE"]
    for name, sel in [("random", main_runs["method"] == "random"),
                      ("GLISTER (R = 2017 FY)", (main_runs["method"] == "glister") & (main_runs["reference"] == "R_FY"))]:
        t = main_runs[sel].groupby("budget")["MSE"]
        ax[0].errorbar(t.mean().index, t.mean(), yerr=t.std(), marker="o", capsize=3, label=name)
    ax[0].axhline(full.mean(), ls="--", c="gray", label="full pool")
    ax[0].axhline(zero, ls=":", c="k", label="predict 0")
    ax[0].set_xlabel("budget (fraction of pool)"); ax[0].set_ylabel("D (2018) MSE")
    ax[0].legend(); ax[0].set_title("Selection vs random at matched budget/updates")

    sub = main_runs[(main_runs["budget"].isin([mid, 1.0]))]
    labels, vals = [], []
    for (m, r), t in sub.groupby(["method", "reference"], sort=False):
        labels.append(m if r == "-" else f"{m}\n{r}")
        vals.append(t["mean_abs_y"].mean())
    ax[1].bar(labels, vals)
    ax[1].set_ylabel("mean |target| of selected rows (%)")
    ax[1].set_title(f"What GLISTER selects (budget {mid})")
    ax[1].tick_params(axis="x", labelsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(d, "fig_selection_summary.png"), dpi=150)
    print(f"\nsaved summaries and fig_selection_summary.png in {d}")


if __name__ == "__main__":
    main()
