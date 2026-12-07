"""
Does news add anything beyond the old price/volume features?

Universe: end-2016 S&P 500 list (same as the reproduction).
Splits (proposal's P/R/D/T order; 2019 is kept LOCKED and never evaluated here):
  train 2012-2016   val 2017   dev 2018   (test 2019 untouched)
Targets:
  raw  : next-day simple return (old project)
  mkt  : next-day return minus the equal-weighted cross-sectional mean that day
         (market-adjusted; removes the market_return_1d effect that dominated before)
Feature sets: price | +L0 counts | +L0+L1 (LM) | +L0+L2 (FinBERT) | +L0+L1+L2
Models: Ridge(alpha=1) and HistGradientBoosting (shallow).
Metrics: RMSE, R2, mean daily Spearman IC (+ t-stat), on all rows and on rows with
firm-specific news. A leaky "same-day news" variant gives an upper bound.

  python -I src/news_ablation.py
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from news_features import L0, L1, L2  # noqa: E402
from price_features import (NUMERIC_FEATURES, ROOT, SECURITIES, TARGET,  # noqa: E402
                            build_features, flag_stitch_jumps, load_prices)

INTERIM = os.path.join(ROOT, "data", "interim")
SPLITS = {"train": (2012, 2016), "val": (2017, 2017), "dev": (2018, 2018)}
FEATURE_SETS = {
    "price": [],
    "price+L0": L0,
    "price+L0+L1(LM)": L0 + L1,
    "price+L0+L2(FinBERT)": L0 + L2,
    "price+L0+L1+L2": L0 + L1 + L2,
}


def load_panel(news_variant):
    tickers = pd.read_csv(SECURITIES)["symbol"].tolist()
    px, _ = load_prices(tickers, "2011-10-01", "2019-12-31")

    # drop a window around split-sized jumps (data artefacts found in the audit)
    flag = flag_stitch_jumps(px)
    bad = px.loc[flag, ["symbol", "date"]]
    px["drop"] = False
    for sym, d in bad.itertuples(index=False):
        m = (px["symbol"] == sym) & px["date"].between(d - pd.Timedelta(days=3),
                                                        d + pd.Timedelta(days=40))
        px.loc[m, "drop"] = True

    df = build_features(px)
    df = df[~df["drop"]]
    df["year"] = df["date"].dt.year
    df["target_mkt"] = df[TARGET] - df.groupby("date")[TARGET].transform("mean")

    nf = pd.read_parquet(os.path.join(INTERIM, f"news_features_{news_variant}.parquet"))
    df = df.merge(nf, on=["symbol", "date"], how="left")
    cols = [c for c in L0 + L1 + L2 if c in df]
    df[cols] = df[cols].fillna(0.0)
    df["n_news"] = df["n_news"].fillna(0.0)
    print(f"[{news_variant}] dropped {len(bad)} artefact jumps; rows {len(df):,}")
    return df


def design(train, cols):
    mu, sd = train[cols].mean(), train[cols].std(ddof=0).replace(0, 1)
    sectors = sorted(train["sector"].unique())

    def make(d):
        x = (d[cols] - mu) / sd
        dummies = pd.get_dummies(pd.Categorical(d["sector"], categories=sectors),
                                 prefix="sector").set_axis(d.index)
        return pd.concat([x, dummies.astype(float)], axis=1)
    return make


def daily_ic(d, pred, y):
    t = pd.DataFrame({"date": d["date"].to_numpy(), "p": pred, "y": y})
    t = t[t.groupby("date")["y"].transform("size") >= 20]
    ic = t.groupby("date").apply(
        lambda g: g["p"].rank().corr(g["y"].rank()) if g["p"].std() > 0 else np.nan,
        include_groups=False).dropna()
    if len(ic) < 2:
        return np.nan, np.nan
    return ic.mean(), ic.mean() / ic.std(ddof=1) * np.sqrt(len(ic))


def metrics(d, pred, y):
    rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
    r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    ic, ic_t = daily_ic(d, pred, y)
    return rmse, r2, ic, ic_t


def run(df, target, models, variant):
    parts = {k: df[df["year"].between(*v)] for k, v in SPLITS.items()}
    rows = []
    for split in ["val", "dev"]:
        d = parts[split]
        y = d[target].to_numpy()
        news_mask = (d["n_news"] > 0).to_numpy()
        for sub, m in [("all", slice(None)), ("news_days", news_mask)]:
            rmse, r2, ic, ic_t = metrics(d[m], np.zeros(m.sum() if sub != "all" else len(d)),
                                         y[m])
            rows.append(dict(variant=variant, target=target, model="Random Walk",
                             features="-", split=split, subset=sub, n=len(y[m]),
                             RMSE=rmse, R2=r2, IC=np.nan, IC_t=np.nan))
    coefs = {}
    for fs_name, extra in FEATURE_SETS.items():
        cols = NUMERIC_FEATURES + [c for c in extra if c in df]
        make = design(parts["train"], cols)
        Xtr, ytr = make(parts["train"]), parts["train"][target].to_numpy()
        for mname, mk in models.items():
            model = mk().fit(Xtr, ytr)
            if mname == "Ridge":
                coefs[fs_name] = pd.Series(model.coef_, index=Xtr.columns)
            for split in ["val", "dev"]:
                d = parts[split]
                pred, y = model.predict(make(d)), d[target].to_numpy()
                news_mask = (d["n_news"] > 0).to_numpy()
                for sub, m in [("all", np.ones(len(d), bool)), ("news_days", news_mask)]:
                    rmse, r2, ic, ic_t = metrics(d[m], pred[m], y[m])
                    rows.append(dict(variant=variant, target=target, model=mname,
                                     features=fs_name, split=split, subset=sub,
                                     n=int(m.sum()), RMSE=rmse, R2=r2, IC=ic, IC_t=ic_t))
            print(f"  {variant} {target} {mname:5s} {fs_name}", flush=True)
    return rows, coefs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "news_ablation"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 500)

    models = {
        "Ridge": lambda: Ridge(alpha=1.0),
        "HGB": lambda: HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05,
                                                     max_iter=200, min_samples_leaf=200,
                                                     random_state=42),
    }
    all_rows = []
    df = load_panel("lag")
    for target in [TARGET, "target_mkt"]:
        rows, coefs = run(df, target, models, "lag")
        all_rows += rows
        pd.DataFrame(coefs).to_csv(os.path.join(args.out, f"ridge_coefs_{target}.csv"))
    # leaky upper bound: same-day news, Ridge only, full feature set
    df_same = load_panel("same")
    for target in [TARGET, "target_mkt"]:
        rows, _ = run(df_same, target, {"Ridge": models["Ridge"]}, "same(leaky)")
        all_rows += [r for r in rows if r["features"] in ("-", "price", "price+L0+L1+L2")]

    res = pd.DataFrame(all_rows)
    res.to_csv(os.path.join(args.out, "ablation_results.csv"), index=False)

    show = res[(res["variant"] == "lag")]
    for target in [TARGET, "target_mkt"]:
        for subset in ["all", "news_days"]:
            t = show[(show["target"] == target) & (show["subset"] == subset)]
            p = t.pivot_table(index=["model", "features"], columns="split",
                              values=["RMSE", "R2", "IC", "IC_t"], sort=False)
            print(f"\n=== target={target}  subset={subset} (n val={t[t.split=='val'].n.iloc[0]:,}"
                  f", dev={t[t.split=='dev'].n.iloc[0]:,}) ===")
            print(p.to_string(float_format=lambda x: f"{x:.6f}" if abs(x) < 0.1 else f"{x:.3f}"))
    leak = res[(res["features"].isin(["price", "price+L0+L1+L2"])) & (res["model"] == "Ridge")
               & (res["subset"] == "all")]
    print("\n=== lag vs same-day (leaky upper bound), Ridge, all rows ===")
    print(leak.pivot_table(index=["target", "variant", "features"], columns="split",
                           values=["R2", "IC"]).to_string(float_format=lambda x: f"{x:.5f}"))
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
