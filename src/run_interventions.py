"""
Phase 3: coverage interventions for reference-based selection.

Diagnosis (Phase 2, outputs/selection/dev): reference-window choice does not matter
beyond resampling noise, but GLISTER concentrates the budget on extreme-|y|,
high-volatility rows of a few symbols, and loses to random at every budget.
So we test fixes that target COVERAGE, each against a matched control.

All methods: same MLP, same 3000 x 512 updates, same budgets, reference = R_FY (2017).

  random          uniform subset (control)
  strat_random    uniform within strata, quotas = pool shares (control for stratification)
  glister         baseline B (gradient dot-product score)
  glister_norm    cosine score: direction of g_i only, magnitude (|residual|) removed
  glister_strat   B's score, hard per-stratum quotas (year x vol20 quintile, 25 strata)
  glister_norm_strat  both
  glister_cov_l{λ}    marginal-coverage term: z-scored B score minus λ * (selected/quota)
                      of the row's k-means cluster (K=50, on standardised features);
                      a soft, facility-location-like diminishing-returns penalty

  python -I src/run_interventions.py --smoke
  python -I src/run_interventions.py
"""

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_selection import (CFG, QUARTERS, coverage, embed, evaluate, load,  # noqa: E402
                           train)
from price_features import ROOT  # noqa: E402

LAMBDAS = [0.5, 1.0, 2.0]


# ------------------------------------------------------------------- strata / clusters

def make_strata(df, pool_idx):
    d = df.iloc[pool_idx]
    vol_q = pd.qcut(d["volatility_20d"], 5, labels=False).to_numpy()
    year = d["date"].dt.year.to_numpy() - 2012
    return (year * 5 + vol_q).astype(np.int64)


def _assign(Z, C, bs=100_000):
    cn = (C ** 2).sum(1)
    return np.concatenate([np.argmin(cn[None, :] - 2 * Z[i:i + bs] @ C.T, axis=1)
                           for i in range(0, len(Z), bs)])


def make_clusters(X, pool_idx, k=50, iters=25, fit_rows=60_000):
    """Plain numpy k-means (Lloyd, k-means++ init on a 60k subsample, then assign
    all pool rows). sklearn's KMeans segfaults next to torch's OpenMP on macOS."""
    rng = np.random.default_rng(0)
    Z = X[pool_idx].astype(np.float64)
    S = Z[rng.choice(len(Z), min(fit_rows, len(Z)), replace=False)]
    C = [S[rng.integers(len(S))]]
    d2 = ((S - C[0]) ** 2).sum(1)
    for _ in range(k - 1):
        C.append(S[rng.choice(len(S), p=d2 / d2.sum())])
        d2 = np.minimum(d2, ((S - C[-1]) ** 2).sum(1))
    C = np.array(C)
    for _ in range(iters):
        a = _assign(S, C)
        for j in range(k):
            if (a == j).any():
                C[j] = S[a == j].mean(0)
    return _assign(Z, C).astype(np.int64)


def quotas(groups, budget):
    share = np.bincount(groups) / len(groups)
    q = np.floor(share * budget).astype(int)
    q[np.argsort(-(share * budget - q))[: budget - q.sum()]] += 1     # largest remainders
    return q


# ------------------------------------------------------------------------ selectors

def scores_setup(model, Xp, yp, Xr, yr):
    Hp, pp = embed(model, Xp)
    Hr, pr = embed(model, Xr)
    Hp = np.hstack([Hp, np.ones((len(Hp), 1), np.float32)])
    Hr = np.hstack([Hr, np.ones((len(Hr), 1), np.float32)])
    return Hp, Hr, pp - yp, pr - yr


def take_with_quota(order, groups, remaining, k):
    """First k items of `order` such that no group exceeds its remaining quota."""
    g = groups[order]
    rank_in_group = pd.Series(g).groupby(g).cumcount().to_numpy()
    ok = rank_in_group < remaining[g]
    return order[ok][:k]


def make_selector(normalize=False, strata=None, clusters=None, lam=0.0,
                  chunks=CFG["greedy_chunks"], eta=CFG["taylor_eta"]):
    def select(model, Xp, yp, Xr, yr, budget):
        Hp, Hr, rp, rr = scores_setup(model, Xp, yp, Xr, yr)
        hp_norm = np.linalg.norm(Hp, axis=1) + 1e-8
        chosen = np.zeros(len(yp), bool)
        rem_s = quotas(strata, budget) if strata is not None else None
        q_c = quotas(clusters, budget).clip(min=1) if clusters is not None else None
        cnt_c = np.zeros(len(q_c), int) if clusters is not None else None
        sizes = np.full(chunks, budget // chunks)
        sizes[: budget - sizes.sum()] += 1
        picked = []
        for k in sizes:
            g_ref = 2 * (rr[:, None] * Hr).mean(0)
            dot = Hp @ g_ref
            if normalize:        # cosine(g_i, g_ref): sign(r_i) * cos(h_i, g_ref)
                score = np.sign(rp) * dot / (hp_norm * (np.linalg.norm(g_ref) + 1e-12))
            else:
                score = 2 * rp * dot
            if clusters is not None:
                live = score[~chosen]
                score = (score - live.mean()) / (live.std() + 1e-12)
                score = score - lam * cnt_c[clusters] / q_c[clusters]
            score[chosen] = -np.inf
            if strata is not None:
                order = np.argsort(-score)
                order = order[~chosen[order]]
                idx = take_with_quota(order, strata, rem_s, k)
                np.subtract.at(rem_s, strata[idx], 1)
            else:
                idx = np.argpartition(-score, k)[:k]
            if clusters is not None:
                np.add.at(cnt_c, clusters[idx], 1)
            chosen[idx] = True
            picked.append(idx)
            g_sel = 2 * (rp[idx, None] * Hp[idx]).mean(0)
            delta = -eta * g_sel
            rp = rp + Hp @ delta
            rr = rr + Hr @ delta
        return np.concatenate(picked)
    return select


def strat_random_init(pool_idx, strata, budget):
    q = quotas(strata, budget)

    def init(rng):
        out = [rng.choice(np.flatnonzero(strata == s), q[s], replace=False)
               for s in range(len(q)) if q[s] > 0]
        return pool_idx[np.concatenate(out)]
    return init


# -------------------------------------------------------------------------- grid

def run_seed(args):
    seed, budgets, steps, final_test, out_dir = args
    torch.set_num_threads(2)
    df, X, y = load()
    roles = df["role"].to_numpy()
    pool_idx = np.flatnonzero(roles == "P")
    ref_idx = np.flatnonzero(np.isin(roles, QUARTERS))
    eval_idx = np.flatnonzero(roles == ("T" if final_test else "D"))
    strata = make_strata(df, pool_idx)
    clusters = make_clusters(X, pool_idx)
    Xe = torch.from_numpy(X[eval_idx])
    rows, subsets = [], {}

    for frac in budgets:
        budget = int(frac * len(pool_idx))
        sr_init = strat_random_init(pool_idx, strata, budget)
        methods = {
            "random": dict(method="random"),
            "strat_random": dict(method="random", init_subset=sr_init),
            "glister": dict(method="glister"),
            "glister_norm": dict(method="glister", selector=make_selector(normalize=True)),
            "glister_strat": dict(method="glister", init_subset=sr_init,
                                  selector=make_selector(strata=strata)),
            "glister_norm_strat": dict(method="glister", init_subset=sr_init,
                                       selector=make_selector(normalize=True, strata=strata)),
            **{f"glister_cov_l{l}": dict(method="glister",
                                         selector=make_selector(clusters=clusters, lam=l))
               for l in LAMBDAS},
        }
        for name, kw in methods.items():
            t0 = time.time()
            model, subset, hist = train(X, y, pool_idx, budget=budget, ref_idx=ref_idx,
                                        seed=seed, cfg=CFG, steps=steps, **kw)
            with torch.no_grad():
                pred = model(Xe).numpy()
            r = dict(seed=seed, method=name, budget=frac, reference="R_FY",
                     seconds=round(time.time() - t0, 1),
                     overlap_between_rounds=float(np.mean(hist)) if hist else np.nan)
            r.update(evaluate(df, eval_idx, pred))
            r.update(coverage(df, subset))
            loc = np.searchsorted(pool_idx, np.sort(subset))
            r["n_strata_hit"] = int(len(np.unique(strata[loc])))
            r["cluster_hhi"] = float(((np.bincount(clusters[loc], minlength=50) / len(loc)) ** 2).sum())
            rows.append(r)
            subsets[f"{name}|{frac}|{seed}"] = np.sort(subset).astype(np.int32)
            print(f"seed {seed} b={frac} {name:20s} MSE={r['MSE']:.4f} "
                  f"|y|={r['mean_abs_y']:.2f} ({r['seconds']}s)", flush=True)

    pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"runs_seed{seed}.csv"), index=False)
    np.savez_compressed(os.path.join(out_dir, f"subsets_seed{seed}.npz"), **subsets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--budgets", type=float, nargs="+", default=[0.05, 0.10, 0.20])
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--final-test", action="store_true")
    args = ap.parse_args()
    tag = "final_test" if args.final_test else ("smoke" if args.smoke else "dev")
    out_dir = os.path.join(ROOT, "outputs", "interventions", tag)
    os.makedirs(out_dir, exist_ok=True)
    extra = {}
    if args.final_test:
        import datetime
        import hashlib
        prereg = os.path.join(ROOT, "outputs", "interventions", "PREREGISTRATION.md")
        with open(prereg, "rb") as f:
            extra = {"preregistration_sha256": hashlib.sha256(f.read()).hexdigest(),
                     "started_at": datetime.datetime.now().isoformat(timespec="seconds")}
        if os.path.exists(os.path.join(out_dir, "runs.csv")):
            sys.exit("final test already run; refusing to run it again")
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(dict(CFG, lambdas=LAMBDAS, **vars(args), **extra), f, indent=2)
    if args.smoke:
        run_seed((0, [0.10], None, args.final_test, out_dir))
        return
    with Pool(args.workers) as p:
        p.map(run_seed, [(s, args.budgets, None, args.final_test, out_dir)
                         for s in range(args.seeds)])
    pd.concat([pd.read_csv(os.path.join(out_dir, f"runs_seed{s}.csv"))
               for s in range(args.seeds)]).to_csv(os.path.join(out_dir, "runs.csv"), index=False)
    print(f"saved {out_dir}/runs.csv")


if __name__ == "__main__":
    main()
