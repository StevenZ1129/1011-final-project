"""Evaluate fixed recency subsets on the development split."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_selection import CFG, evaluate, load, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("--half-life-days", type=float, default=365)
    args = parser.parse_args()
    if not np.isfinite(args.half_life_days) or args.half_life_days <= 0:
        parser.error("--half-life-days must be finite and positive")
    torch.set_num_threads(2)
    df, X, y = load(args.panel, filters=[("role", "in", ["P", "D"])])
    pool = np.flatnonzero(df.role.eq("P"))
    dev = np.flatnonzero(df.role.eq("D"))
    assert df.iloc[pool].date.dt.year.between(2012, 2016).all() and len(pool)
    assert df.iloc[dev].date.dt.year.eq(2018).all() and len(dev)
    dates = df.iloc[pool].date
    age = (dates.max() - dates).dt.days.to_numpy()
    weights = np.exp2(-age / args.half_life_days)
    weights /= weights.sum()
    rows = []
    for frac in (0.05, 0.10, 0.20):
        budget = int(frac * len(pool))
        for seed in range(5):
            # Shuffle ties so the cutoff date does not favor specific tickers.
            shuffled = np.random.default_rng(seed).permutation(len(pool))
            recent = pool[shuffled[np.argsort(age[shuffled], kind="stable")][:budget]]
            for method, select in (
                ("most_recent", lambda rng: recent),
                ("time_weighted", lambda rng: rng.choice(pool, budget, replace=False, p=weights)),
            ):
                model, subset, _ = train(X, y, pool, "random", budget, None, seed, CFG,
                                         init_subset=select)
                with torch.no_grad():
                    pred = model(torch.from_numpy(X[dev])).numpy()
                scores = evaluate(df, dev, pred)
                rows.append(dict(method=method, budget=frac, seed=seed, n_train=len(subset),
                                 half_life_days=args.half_life_days if method == "time_weighted" else None,
                                 **scores))
                print(method, frac, seed, scores["MSE"], flush=True)
    output = Path(__file__).resolve().parents[1] / "outputs" / "recency" / "dev"
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "runs.csv", index=False)


if __name__ == "__main__":
    main()
