"""
Build the modelling panel used by the data-selection experiments.

Rows: stock-days (end-2016 S&P 500 universe, FNSPID prices), features =
old price features + news L0/L1/L2 ("lag" timing), target = next-day
market-adjusted return (in percent).

Chronological roles (proposal: P / R / D / T):
  P  candidate pool        2012-2016
  R  reference windows     2017 (quarters Q1..Q4, and the full year)
  D  development           2018
  T  locked test           2019   (never evaluated unless --final-test is passed
                                   to run_selection.py)
Purging: the target of the last trading day of each role (and of each R quarter)
is a return that ends inside the next role, so those rows are dropped.

Output: data/interim/panel.parquet
"""

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from news_ablation import load_panel  # noqa: E402
from news_features import L0, L1, L2  # noqa: E402
from price_features import NUMERIC_FEATURES, ROOT  # noqa: E402

OUT = os.path.join(ROOT, "data", "interim", "panel.parquet")
FEATURES = NUMERIC_FEATURES + L0 + L1 + L2


def role(d):
    y, q = d.dt.year, d.dt.quarter
    r = pd.Series("", index=d.index)
    r[y.between(2012, 2016)] = "P"
    for k in range(1, 5):
        r[(y == 2017) & (q == k)] = f"R_Q{k}"
    r[y == 2018] = "D"
    r[y == 2019] = "T"
    return r


def main():
    df = load_panel("lag")
    df["role"] = role(df["date"])
    df = df[df["role"] != ""].copy()

    # purge the last trading day of every role / quarter block
    last_day = df.groupby("role")["date"].transform("max")
    n0 = len(df)
    df = df[df["date"] != last_day]
    print(f"purged {n0 - len(df):,} boundary rows")

    df["y"] = df["target_mkt"] * 100.0          # percent
    df["y_raw"] = df["target_1_days_return"] * 100.0
    keep = ["symbol", "date", "role", "sector", "y", "y_raw", "volume", "n_news"] + FEATURES
    df = df[keep].reset_index(drop=True)
    df.to_parquet(OUT, index=False)
    print(df.groupby("role").agg(rows=("y", "size"), days=("date", "nunique"),
                                 news_share=("has_news", "mean"),
                                 y_std=("y", "std")).to_string())
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
