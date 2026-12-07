"""
Aggregate headline scores to stock-day news features.

Timing rule (the audit showed timestamps are date-only):
  a headline dated d (calendar day) might have been published after the close of d,
  so it is first usable at the close of the first trading day STRICTLY AFTER d
  ("lag" features, used for all real experiments).
  A "same" variant (first trading day >= d) is also written; it leaks after-close news
  and is only an upper-bound diagnostic.

Feature row (symbol, t) summarises the headlines that became usable at t, i.e. the
fresh news since the previous trading day. List headlines (same title on >= 5
tickers) count toward n_news_all only; sentiment uses firm-specific headlines.

Output: data/interim/news_features_lag.parquet, news_features_same.parquet
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from price_features import load_prices  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
INTERIM = os.path.join(ROOT, "data", "interim")

L0 = ["has_news", "log_n_news", "log_n_news_all", "abnormal_news"]
L1 = ["lm_tone_mean", "lm_negative_mean", "lm_positive_mean", "lm_uncertainty_mean",
      "lm_litigious_mean"]
L2 = ["fb_net_mean", "fb_negative_mean", "fb_positive_mean", "fb_net_min", "fb_net_max",
      "fb_share_negative"]


def trading_calendar(symbols, start, end):
    px, _ = load_prices(symbols, start, end)
    counts = px.groupby("date")["symbol"].size()
    return pd.DatetimeIndex(counts[counts >= 0.5 * counts.max()].index).sort_values()


def map_to_trading_day(dates, cal, strictly_after):
    pos = np.searchsorted(cal.values, dates.values, side="right" if strictly_after else "left")
    out = pd.Series(pd.NaT, index=dates.index, dtype="datetime64[ns]")
    ok = pos < len(cal)
    out[ok] = cal.values[pos[ok]]
    return out


def aggregate(news, panel_index):
    firm = news[~news["is_list"]]
    g_all = news.groupby(["symbol", "t"]).size().rename("n_news_all")
    g = firm.groupby(["symbol", "t"])
    feats = pd.DataFrame({
        "n_news": g.size(),
        "lm_tone_mean": g["lm_tone"].mean(),
        "lm_negative_mean": g["lm_negative"].mean(),
        "lm_positive_mean": g["lm_positive"].mean(),
        "lm_uncertainty_mean": g["lm_uncertainty"].mean(),
        "lm_litigious_mean": g["lm_litigious"].mean(),
    })
    if "fb_net" in firm:
        feats = feats.join(pd.DataFrame({
            "fb_net_mean": g["fb_net"].mean(),
            "fb_negative_mean": g["fb_negative"].mean(),
            "fb_positive_mean": g["fb_positive"].mean(),
            "fb_net_min": g["fb_net"].min(),
            "fb_net_max": g["fb_net"].max(),
            "fb_share_negative": g["fb_is_negative"].mean(),
        }))
    feats = feats.join(g_all, how="outer")

    # full panel so "no news" days are explicit zeros
    out = feats.reindex(panel_index).fillna(0.0)
    out["has_news"] = (out["n_news"] > 0).astype(float)
    out["log_n_news"] = np.log1p(out["n_news"])
    out["log_n_news_all"] = np.log1p(out["n_news_all"])
    out = out.reset_index().sort_values(["symbol", "t"])
    prior = out.groupby("symbol")["log_n_news"].transform(
        lambda x: x.rolling(20, min_periods=5).mean().shift(1))
    out["abnormal_news"] = (out["log_n_news"] - prior).fillna(0.0)
    return out.rename(columns={"t": "date"})


def main():
    news = pd.read_parquet(os.path.join(INTERIM, "news_headlines.parquet"),
                           columns=["symbol", "date", "title_norm", "is_list"])
    scores = pd.read_parquet(os.path.join(INTERIM, "headline_scores.parquet"))
    if "fb_negative" in scores:
        scores["fb_is_negative"] = (
            scores[["fb_positive", "fb_negative", "fb_neutral"]].idxmax(axis=1)
            == "fb_negative").astype(float)
    news = news.merge(scores, on="title_norm", how="left")

    symbols = sorted(news["symbol"].unique())
    cal = trading_calendar(symbols, news["date"].min(), news["date"].max() + pd.Timedelta(days=10))
    px, _ = load_prices(symbols, cal[0], cal[-1])
    panel_index = pd.MultiIndex.from_frame(
        px[px["date"].isin(cal)][["symbol", "date"]].rename(columns={"date": "t"}))

    for name, strict in [("lag", True), ("same", False)]:
        n = news.copy()
        n["t"] = map_to_trading_day(n["date"], cal, strictly_after=strict)
        n = n.dropna(subset=["t"])
        feats = aggregate(n, panel_index)
        path = os.path.join(INTERIM, f"news_features_{name}.parquet")
        feats.to_parquet(path, index=False)
        yr = feats.groupby(feats["date"].dt.year)["has_news"].mean()
        print(f"{name}: {len(feats):,} stock-days; share with firm news by year:")
        print("  " + "  ".join(f"{y}:{v:.2f}" for y, v in yr.items()))


if __name__ == "__main__":
    main()
