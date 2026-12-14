"""
Reference-based training-data selection under temporal shift (Phase 1-2).

Learner  : small MLP (in -> 64 -> 32 -> 1, ReLU, Adam), trained for a FIXED number of
           updates (steps x batch) for every method, so subset size and update counts
           are matched.
Methods  : full    - all of P
           random  - fixed uniform subset of P of size budget
           glister - GLISTER-online style: warm start on a random subset, then every
                     `reselect_every` steps re-select the subset that maximises the
                     reference-set log-likelihood (= minimises reference MSE) under a
                     first-order Taylor approximation, using last-layer gradients and a
                     batched greedy with one-step updates between chunks
                     (Killamsetty et al., 2021, adapted to regression).
Reference: R_Q1..R_Q4 (equal-sized 2017 quarters), R_FY (all of 2017),
           and bootstrap resamples of trading days *within* each quarter (to separate
           window effects from reference sampling noise).
Evaluate : D (2018). T (2019) only with --final-test.

  python -I src/run_selection.py --smoke            # 1 seed, few steps
  python -I src/run_selection.py                    # full grid, parallel over seeds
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
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_panel import FEATURES  # noqa: E402
from price_features import ROOT  # noqa: E402

PANEL = os.path.join(ROOT, "data", "interim", "panel.parquet")
QUARTERS = ["R_Q1", "R_Q2", "R_Q3", "R_Q4"]

CFG = dict(steps=3000, batch=512, lr=1e-3, weight_decay=1e-5, reselect_every=500,
           greedy_chunks=20, taylor_eta=0.05)


# ----------------------------------------------------------------------------- data

def load(path=PANEL, filters=None):
    """Load the panel. `path` defaults to data/interim/panel.parquet; `filters` is
    passed to pd.read_parquet (e.g. [("role", "in", ["P", "D"])]). Standardisation
    always uses the P rows, and the sector dummies always use every sector in the
    file, so filtering rows does not change the feature columns."""
    df = pd.read_parquet(path, filters=filters).reset_index(drop=True)
    sectors = sorted(pd.read_parquet(path, columns=["sector"])["sector"].unique())
    pool = df["role"] == "P"
    if not pool.any():
        raise ValueError("load(): the P rows are needed for standardisation")
    mu = df.loc[pool, FEATURES].mean()
    sd = df.loc[pool, FEATURES].std(ddof=0).replace(0, 1)
    X = ((df[FEATURES] - mu) / sd).to_numpy(np.float32)
    S = pd.get_dummies(pd.Categorical(df["sector"], categories=sectors)).to_numpy(np.float32)
    X = np.concatenate([X, S], axis=1)
    return df, X, df["y"].to_numpy(np.float32)


# --------------------------------------------------------------------------- learner

class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU())
        self.head = nn.Linear(32, 1)

    def forward(self, x):
        return self.head(self.body(x)).squeeze(-1)


@torch.no_grad()
def embed(model, X, bs=65536):
    H, P = [], []
    for i in range(0, len(X), bs):
        h = model.body(X[i:i + bs])
        H.append(h)
        P.append(model.head(h).squeeze(-1))
    return torch.cat(H).numpy(), torch.cat(P).numpy()


def glister_select(model, Xp, yp, Xr, yr, budget, chunks, eta):
    """Batched greedy GLISTER with last-layer gradients for squared loss."""
    Hp, pp = embed(model, Xp)
    Hr, pr = embed(model, Xr)
    Hp = np.hstack([Hp, np.ones((len(Hp), 1), np.float32)])
    Hr = np.hstack([Hr, np.ones((len(Hr), 1), np.float32)])
    rp, rr = pp - yp, pr - yr                         # residuals
    chosen = np.zeros(len(yp), bool)
    sizes = np.full(chunks, budget // chunks)
    sizes[: budget - sizes.sum()] += 1
    picked = []
    for k in sizes:
        g_ref = 2 * (rr[:, None] * Hr).mean(0)        # d(reference MSE)/d(head)
        score = 2 * rp * (Hp @ g_ref)                 # g_i . g_ref
        score[chosen] = -np.inf
        idx = np.argpartition(-score, k)[:k]
        chosen[idx] = True
        picked.append(idx)
        g_sel = 2 * (rp[idx, None] * Hp[idx]).mean(0)
        delta = -eta * g_sel                          # one-step update of the head
        rp = rp + Hp @ delta
        rr = rr + Hr @ delta
    return np.concatenate(picked)


def train(X, y, pool_idx, method, budget, ref_idx, seed, cfg, steps=None,
          init_subset=None, selector=None):
    """method: "full" | "random" | "glister". For coverage-aware variants pass
    `selector(model, Xp, yp, Xr, yr, budget) -> local indices` (used with "glister")
    and/or `init_subset(rng) -> global indices` (warm start / fixed subset)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    steps = steps or cfg["steps"]
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    model = MLP(X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    if method == "full":
        subset = pool_idx
    elif init_subset is not None:
        subset = init_subset(rng)
    else:
        subset = rng.choice(pool_idx, budget, replace=False)   # random / warm start
    select = selector or (lambda m, Xp, yp, Xr, yr, b: glister_select(
        m, Xp, yp, Xr, yr, b, cfg["greedy_chunks"], cfg["taylor_eta"]))
    history = []
    for step in range(steps):
        if method == "glister" and step > 0 and step % cfg["reselect_every"] == 0:
            model.eval()
            local = select(model, Xt[pool_idx], y[pool_idx], Xt[ref_idx], y[ref_idx], budget)
            new = pool_idx[local]
            history.append(len(np.intersect1d(new, subset)) / budget)
            subset = new
            model.train()
        b = subset[rng.integers(0, len(subset), cfg["batch"])]
        loss = nn.functional.mse_loss(model(Xt[b]), yt[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    return model, subset, history


# ------------------------------------------------------------------------ evaluation

def evaluate(df, idx, pred):
    d = df.iloc[idx]
    y = d["y"].to_numpy()
    err = (pred - y) ** 2
    month = d["date"].dt.to_period("M").to_numpy()
    mse_month = pd.Series(err).groupby(month).mean()
    t = pd.DataFrame({"date": d["date"].to_numpy(), "p": pred, "y": y})
    ic = t.groupby("date").apply(lambda g: g["p"].rank().corr(g["y"].rank())
                                 if g["p"].std() > 0 else np.nan, include_groups=False)
    news = d["n_news"].to_numpy() > 0
    return {
        "MSE": float(err.mean()), "MAE": float(np.abs(pred - y).mean()),
        "R2": float(1 - err.sum() / ((y - y.mean()) ** 2).sum()),
        "IC": float(ic.mean()), "IC_t": float(ic.mean() / ic.std() * np.sqrt(ic.count())),
        "worst_month_MSE": float(mse_month.max()),
        "MSE_news_days": float(err[news].mean()),
        "monthly_MSE": json.dumps({str(k): round(v, 5) for k, v in mse_month.items()}),
    }


def coverage(df, sel):
    d = df.iloc[sel]
    sym = d["symbol"].value_counts(normalize=True)
    out = {f"share_{y}": float((d["date"].dt.year == y).mean()) for y in range(2012, 2017)}
    out.update(
        news_share=float((d["n_news"] > 0).mean()),
        mean_abs_y=float(d["y"].abs().mean()),
        mean_vol20=float(d["volatility_20d"].mean()),
        symbols=int(d["symbol"].nunique()),
        top20_symbol_share=float(sym.head(20).sum()),
        symbol_hhi=float((sym ** 2).sum()),
        sector_hhi=float((d["sector"].value_counts(normalize=True) ** 2).sum()),
    )
    return out


# ------------------------------------------------------------------------- the grid

def reference_sets(df, rng, n_resamples):
    roles = df["role"].to_numpy()
    refs = {q: np.flatnonzero(roles == q) for q in QUARTERS}
    refs["R_FY"] = np.flatnonzero(np.isin(roles, QUARTERS))
    resampled = {}
    for q in QUARTERS:
        days = df.loc[refs[q], "date"].to_numpy()
        uniq = np.unique(days)
        by_day = [refs[q][days == dd] for dd in uniq]
        for b in range(n_resamples):
            draw = rng.integers(0, len(uniq), len(uniq))
            resampled[f"{q}_boot{b}"] = np.concatenate([by_day[k] for k in draw])
    return refs, resampled


def run_seed(args):
    seed, budgets, n_resamples, steps, final_test, out_dir = args
    torch.set_num_threads(2)
    df, X, y = load()
    roles = df["role"].to_numpy()
    pool_idx = np.flatnonzero(roles == "P")
    eval_idx = np.flatnonzero(roles == ("T" if final_test else "D"))
    refs, resampled = reference_sets(df, np.random.default_rng(1000 + seed), n_resamples)
    Xe = torch.from_numpy(X[eval_idx])

    rows, subsets = [], {}

    def record(method, budget_frac, ref_name, model, subset, hist, t0):
        with torch.no_grad():
            pred = model(Xe).numpy()
        r = dict(seed=seed, method=method, budget=budget_frac, reference=ref_name,
                 n_train=len(subset), seconds=round(time.time() - t0, 1),
                 overlap_between_rounds=float(np.mean(hist)) if hist else np.nan)
        r.update(evaluate(df, eval_idx, pred))
        r.update(coverage(df, subset))
        rows.append(r)
        subsets[f"{method}|{budget_frac}|{ref_name}|{seed}"] = np.sort(subset).astype(np.int32)
        print(f"seed {seed} {method:7s} b={budget_frac} ref={ref_name:12s} "
              f"MSE={r['MSE']:.5f} IC={r['IC']:.4f} ({r['seconds']}s)", flush=True)

    t0 = time.time()
    m, s, h = train(X, y, pool_idx, "full", len(pool_idx), None, seed, CFG, steps)
    record("full", 1.0, "-", m, s, h, t0)
    for frac in budgets:
        budget = int(frac * len(pool_idx))
        t0 = time.time()
        m, s, h = train(X, y, pool_idx, "random", budget, None, seed, CFG, steps)
        record("random", frac, "-", m, s, h, t0)
        for name, ref in refs.items():
            t0 = time.time()
            m, s, h = train(X, y, pool_idx, "glister", budget, ref, seed, CFG, steps)
            record("glister", frac, name, m, s, h, t0)
        if frac == budgets[len(budgets) // 2]:          # resampling only at the middle budget
            for name, ref in resampled.items():
                t0 = time.time()
                m, s, h = train(X, y, pool_idx, "glister", budget, ref, seed, CFG, steps)
                record("glister", frac, name, m, s, h, t0)

    pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"runs_seed{seed}.csv"), index=False)
    np.savez_compressed(os.path.join(out_dir, f"subsets_seed{seed}.npz"), **subsets)
    return len(rows)


def baselines(out_dir, final_test):
    from sklearn.linear_model import Ridge
    from price_features import NUMERIC_FEATURES
    df, X, y = load()
    roles = df["role"].to_numpy()
    pool_idx = np.flatnonzero(roles == "P")
    eval_idx = np.flatnonzero(roles == ("T" if final_test else "D"))
    rows = [dict(method="zero", **evaluate(df, eval_idx, np.zeros(len(eval_idx))))]
    price_cols = [FEATURES.index(c) for c in NUMERIC_FEATURES] + \
        list(range(len(FEATURES), X.shape[1]))
    for name, cols in [("ridge_price_only", price_cols), ("ridge_all", list(range(X.shape[1])))]:
        m = Ridge(alpha=1.0).fit(X[pool_idx][:, cols], y[pool_idx])
        rows.append(dict(method=name, **evaluate(df, eval_idx, m.predict(X[eval_idx][:, cols]))))
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "baselines.csv"), index=False)
    print(pd.DataFrame(rows).drop(columns="monthly_MSE").to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--budgets", type=float, nargs="+", default=[0.05, 0.10, 0.20])
    ap.add_argument("--resamples", type=int, default=3)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--final-test", action="store_true",
                    help="evaluate on the locked 2019 test set (do this once, at the end)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tag = "final_test" if args.final_test else ("smoke" if args.smoke else "dev")
    out_dir = args.out or os.path.join(ROOT, "outputs", "selection", tag)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(dict(CFG, **vars(args)), f, indent=2)

    if args.smoke:
        run_seed((0, [0.10], 1, None, args.final_test, out_dir))
        return
    baselines(out_dir, args.final_test)
    jobs = [(s, args.budgets, args.resamples, None, args.final_test, out_dir)
            for s in range(args.seeds)]
    with Pool(args.workers) as p:
        p.map(run_seed, jobs)
    pd.concat([pd.read_csv(os.path.join(out_dir, f"runs_seed{s}.csv"))
               for s in range(args.seeds)]).to_csv(os.path.join(out_dir, "runs.csv"), index=False)
    print(f"saved {out_dir}/runs.csv")


if __name__ == "__main__":
    main()
