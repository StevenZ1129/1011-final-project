"""
Evaluate the pre-registered comparisons (outputs/interventions/PREREGISTRATION.md)
on the locked 2019 test run (outputs/interventions/final_test/).

Primary: paired t-tests on T-MSE (5 seeds), Holm correction over the 7 tests.
Secondary: descriptive tables, D vs T side by side.
"""

import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from price_features import ROOT  # noqa: E402

BASE = os.path.join(ROOT, "outputs", "interventions")
TESTS = [("H1a", "glister", "random", 0.05), ("H1b", "glister", "random", 0.10),
         ("H1c", "glister", "random", 0.20),
         ("H2a", "glister_norm", "glister", 0.05), ("H2b", "glister_norm", "glister", 0.10),
         ("H2c", "glister_norm", "glister", 0.20),
         ("H3", "glister_norm_strat", "random", 0.05)]


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired_rows(runs, metric="MSE"):
    rows = []
    for hid, a, b, budget in TESTS:
        x = runs[(runs.method == a) & (runs.budget == budget)].set_index("seed")[metric]
        y = runs[(runs.method == b) & (runs.budget == budget)].set_index("seed")[metric]
        d = (x - y).dropna()
        se = d.std(ddof=1) / np.sqrt(len(d))
        tval = d.mean() / se
        p = 2 * stats.t.sf(abs(tval), len(d) - 1)
        h = stats.t.ppf(0.975, len(d) - 1) * se
        rows.append(dict(id=hid, comparison=f"{a} - {b}", budget=budget, mean_diff=d.mean(),
                         ci_low=d.mean() - h, ci_high=d.mean() + h, t=tval, p=p,
                         wins_for_first=f"{int((d < 0).sum())}/{len(d)}"))
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p"].to_numpy())
    out["confirmed"] = out["p_holm"] < 0.05
    return out


def main():
    pd.set_option("display.width", 220, "display.max_columns", 30)
    cfg = json.load(open(os.path.join(BASE, "final_test", "config.json")))
    with open(os.path.join(BASE, "PREREGISTRATION.md"), "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    print(f"pre-registration hash at run time : {cfg['preregistration_sha256']}")
    print(f"pre-registration hash now         : {sha}  "
          f"({'unchanged' if sha == cfg['preregistration_sha256'] else 'CHANGED'})")
    print(f"test run started at {cfg['started_at']}\n")

    test = pd.read_csv(os.path.join(BASE, "final_test", "runs.csv"))
    dev = pd.read_csv(os.path.join(BASE, "dev", "runs.csv"))

    panel = pd.read_parquet(os.path.join(ROOT, "data", "interim", "panel.parquet"),
                            columns=["role", "y"])
    zero_T = float((panel.loc[panel.role == "T", "y"] ** 2).mean())

    prim = paired_rows(test)
    print("=== PRIMARY: pre-registered paired tests on T (2019) MSE, Holm over 7 ===")
    print(prim.round(4).to_string(index=False))
    prim.to_csv(os.path.join(BASE, "final_test", "preregistered_tests.csv"), index=False)

    dev_p = paired_rows(dev)[["id", "mean_diff", "p"]].rename(
        columns={"mean_diff": "D_mean_diff", "p": "D_p"})
    side = prim[["id", "comparison", "budget", "mean_diff", "p_holm"]].rename(
        columns={"mean_diff": "T_mean_diff"}).merge(dev_p, on="id")
    print("\n=== same comparisons: D (2018, used for design) vs T (2019, locked) ===")
    print(side[["id", "comparison", "budget", "D_mean_diff", "T_mean_diff", "p_holm"]]
          .round(4).to_string(index=False))

    print("\n=== SECONDARY (descriptive) ===")
    for m in ["worst_month_MSE", "MAE", "IC", "MSE_news_days"]:
        s = paired_rows(test, m)[["id", "comparison", "budget", "mean_diff", "wins_for_first"]]
        s = s.rename(columns={"mean_diff": f"d_{m}"})
        print(s.round(4).to_string(index=False)); print()

    g = test.groupby(["budget", "method"], sort=False)
    table = pd.DataFrame({
        "T_MSE": g["MSE"].mean().round(4).astype(str) + " ± " + g["MSE"].std().round(4).astype(str),
        "T_worst_month": g["worst_month_MSE"].mean().round(3),
        "T_IC": g["IC"].mean().round(4),
        "mean_abs_y": g["mean_abs_y"].mean().round(2),
        "top20_sym": g["top20_symbol_share"].mean().round(3),
        "cluster_hhi": g["cluster_hhi"].mean().round(4),
    })
    print(f"=== all methods on T (descriptive); predict-0 MSE on T = {zero_T:.4f} ===")
    print(table.to_string())
    table.to_csv(os.path.join(BASE, "final_test", "summary_all_methods.csv"))


if __name__ == "__main__":
    main()
