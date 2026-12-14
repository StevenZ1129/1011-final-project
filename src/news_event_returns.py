"""
Average market-adjusted return around the news, by headline sentiment.

A plain-number version of the event-window analysis in news_diagnostics.py: for
stock-days with firm-specific news (lagged features, usable at the close of day t),
split by the sign of the mean FinBERT net score and report the mean market-adjusted
return (%) on trading days k = -2 .. +2.
  k = 0  : close(t-1) -> close(t)
  k = +1 : close(t)   -> close(t+1)   <- what the forecasting models predict
Years 2012-2018 (2019 locked), same price cleaning as news_diagnostics.py.
"""

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from price_features import ROOT, SECURITIES, load_prices  # noqa: E402

INTERIM = os.path.join(ROOT, "data", "interim")


def main():
    tickers = pd.read_csv(SECURITIES)["symbol"].tolist()
    px, _ = load_prices(tickers, "2011-10-01", "2019-01-31")
    px["ret"] = px.groupby("symbol")["close"].pct_change(fill_method=None)
    px = px[px["ret"].abs() < 0.45]                     # drop artefact jumps
    px["ret_mkt"] = px["ret"] - px.groupby("date")["ret"].transform("mean")
    px = px.sort_values(["symbol", "date"])
    rcols = []
    for k in range(-2, 3):
        c = f"r{k:+d}"
        px[c] = 100 * px.groupby("symbol")["ret_mkt"].shift(-k)
        rcols.append(c)

    nf = pd.read_parquet(os.path.join(INTERIM, "news_features_lag.parquet"))
    d = nf[nf["has_news"] > 0].merge(px[["symbol", "date"] + rcols], on=["symbol", "date"])
    d = d[d["date"].dt.year.between(2012, 2018)].dropna(subset=["fb_net_mean"])
    d["group"] = pd.cut(d["fb_net_mean"], [-1.01, -1e-9, 1e-9, 1.01],
                        labels=["negative", "neutral", "positive"])
    res = d.groupby("group", observed=True)[rcols].mean()
    res.insert(0, "n", d.groupby("group", observed=True).size())
    out = os.path.join(ROOT, "outputs", "news_ablation", "sentiment_event_returns.csv")
    res.to_csv(out)
    print(res.round(3).to_string())
    print("wrote", out)


if __name__ == "__main__":
    main()
