"""
Summarise outputs/interventions/dev: performance vs random and vs GLISTER (paired by
seed), coverage of the selected subsets, and a mechanism plot (|y| of the selected
rows vs D-MSE across all runs).
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from price_features import ROOT  # noqa: E402

ORDER = ["random", "strat_random", "glister", "glister_norm", "glister_strat",
         "glister_norm_strat", "glister_cov_l0.5", "glister_cov_l1.0", "glister_cov_l2.0"]


def paired(runs, ref):
    base = runs[runs["method"] == ref].set_index(["seed", "budget"])
    out = []
    for (m, b), t in runs.groupby(["method", "budget"]):
        if m == ref:
            continue
        d = t.set_index("seed")["MSE"] - base.xs(b, level="budget")["MSE"]
        dw = t.set_index("seed")["worst_month_MSE"] - base.xs(b, level="budget")["worst_month_MSE"]
        out.append(dict(method=m, budget=b, dMSE=d.mean(), se=d.std() / np.sqrt(len(d)),
                        t=d.mean() / (d.std() / np.sqrt(len(d)) + 1e-12),
                        wins=f"{int((d < 0).sum())}/{len(d)}", d_worst_month=dw.mean()))
    o = pd.DataFrame(out)
    o["method"] = pd.Categorical(o["method"], ORDER, ordered=True)
    return o.sort_values(["budget", "method"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(ROOT, "outputs", "interventions", "dev"))
    args = ap.parse_args()
    d = args.dir
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 200)
    runs = pd.read_csv(os.path.join(d, "runs.csv"))
    runs["method"] = pd.Categorical(runs["method"], ORDER, ordered=True)
    zero = pd.read_csv(os.path.join(ROOT, "outputs", "selection", "dev", "baselines.csv")) \
        .set_index("method").loc["zero", "MSE"]

    g = runs.groupby(["budget", "method"], observed=True)
    perf = pd.DataFrame({
        "MSE": g["MSE"].mean().round(4).astype(str) + " ± " + g["MSE"].std().round(4).astype(str),
        "worst_month": g["worst_month_MSE"].mean().round(3),
        "MSE_news_days": g["MSE_news_days"].mean().round(3),
        "IC": g["IC"].mean().round(4),
        "mean_abs_y": g["mean_abs_y"].mean().round(2),
        "vol20": g["mean_vol20"].mean().round(4),
        "top20_sym": g["top20_symbol_share"].mean().round(3),
        "cluster_hhi": g["cluster_hhi"].mean().round(4),
        "share_2016": g["share_2016"].mean().round(3),
    })
    print(f"=== D (2018) results, mean over seeds; predict-0 MSE = {zero:.4f} ===")
    print(perf.to_string())
    perf.to_csv(os.path.join(d, "summary_performance_coverage.csv"))

    for ref in ["random", "glister"]:
        p = paired(runs, ref)
        print(f"\n=== paired difference vs {ref} (negative dMSE = better) ===")
        print(p.round(4).to_string(index=False))
        p.to_csv(os.path.join(d, f"summary_paired_vs_{ref}.csv"), index=False)

    # ---- figures
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    show = ["random", "strat_random", "glister", "glister_norm", "glister_norm_strat",
            "glister_cov_l2.0"]
    for m in show:
        t = runs[runs["method"] == m].groupby("budget")["MSE"]
        ax[0].errorbar(t.mean().index, t.mean(), yerr=t.std(), marker="o", capsize=3, label=m)
    ax[0].axhline(zero, ls=":", c="k", label="predict 0")
    ax[0].set_xlabel("budget (fraction of pool)"); ax[0].set_ylabel("D (2018) MSE")
    ax[0].set_ylim(zero * 0.99, None); ax[0].legend(fontsize=8)
    ax[0].set_title("Coverage interventions, matched budget and updates")
    for m in ORDER:
        t = runs[runs["method"] == m]
        ax[1].scatter(t["mean_abs_y"], t["MSE"], s=14, label=m)
    ax[1].set_xlabel("mean |target| of selected training rows (%)")
    ax[1].set_ylabel("D (2018) MSE"); ax[1].set_yscale("log")
    ax[1].set_title("Selecting extreme returns predicts worse D error")
    ax[1].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(d, "fig_interventions.png"), dpi=150)
    r = np.corrcoef(runs["mean_abs_y"], np.log(runs["MSE"]))[0, 1]
    print(f"\ncorr(mean |y| selected, log D-MSE) over {len(runs)} runs: {r:.3f}")
    print(f"saved summaries and fig_interventions.png in {d}")


if __name__ == "__main__":
    main()
