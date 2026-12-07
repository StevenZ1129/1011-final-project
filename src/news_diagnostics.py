"""
Is the news signal real but already priced in?

For stock-days with firm-specific news, correlate sentiment (FinBERT net, LM tone)
with market-adjusted returns on trading days k = -2 .. +2 around the feature date t:
  k = 0  : close(t-1) -> close(t)
  k = +1 : close(t)   -> close(t+1)   <- what the forecasting models predict
Done for the "lag" features (news dated before t) and the "same" features
(news dated t, may include after-close news). Mean daily Spearman IC + t-stat,
years 2012-2018 (2019 locked).
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from price_features import ROOT, SECURITIES, load_prices  # noqa: E402

INTERIM = os.path.join(ROOT, "data", "interim")
SIGNALS = ["fb_net_mean", "lm_tone_mean", "fb_share_negative", "log_n_news"]


def main():
    tickers = pd.read_csv(SECURITIES)["symbol"].tolist()
    px, _ = load_prices(tickers, "2011-10-01", "2019-01-31")
    px["ret"] = px.groupby("symbol")["close"].pct_change(fill_method=None)
    px = px[px["ret"].abs() < 0.45]                     # drop artefact jumps
    px["ret_mkt"] = px["ret"] - px.groupby("date")["ret"].transform("mean")
    px = px.sort_values(["symbol", "date"])
    for k in range(-2, 3):
        px[f"r{k:+d}"] = px.groupby("symbol")["ret_mkt"].shift(-k)
    rcols = [f"r{k:+d}" for k in range(-2, 3)]

    rows = []
    for variant in ["lag", "same"]:
        nf = pd.read_parquet(os.path.join(INTERIM, f"news_features_{variant}.parquet"))
        d = nf[nf["has_news"] > 0].merge(px[["symbol", "date"] + rcols],
                                         on=["symbol", "date"])
        d = d[d["date"].dt.year.between(2012, 2018)]
        for s in SIGNALS:
            row = {"variant": variant, "signal": s, "n": len(d)}
            for r in rcols:
                t = d[["date", s, r]].dropna()
                t = t[t.groupby("date")[s].transform("size") >= 20]
                ic = t.groupby("date").apply(
                    lambda g: g[s].rank().corr(g[r].rank()), include_groups=False).dropna()
                row[f"IC_{r}"] = ic.mean()
                row[f"t_{r}"] = ic.mean() / ic.std(ddof=1) * np.sqrt(len(ic))
            rows.append(row)
    res = pd.DataFrame(rows)
    out = os.path.join(ROOT, "outputs", "news_ablation", "sentiment_event_ic.csv")
    res.to_csv(out, index=False)
    pd.set_option("display.width", 220)
    print(res[["variant", "signal", "n"] + [f"IC_{r}" for r in rcols]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print()
    print(res[["variant", "signal"] + [f"t_{r}" for r in rcols]]
          .to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
