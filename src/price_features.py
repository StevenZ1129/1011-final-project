"""
Load FNSPID daily prices and build the price/volume feature set of the old
ML project (ml_final_project.py), unchanged, so NLP features can be added on top.

Conventions (checked on the raw files):
  * per-ticker CSVs in full_history.zip; column order varies between files,
    file names are sometimes lower-case (e.g. nvda.csv).
  * `close`/`open`/`high`/`low`/`volume` are split-adjusted (Yahoo convention),
    matching Kaggle's prices-split-adjusted.csv used by the old project.
    `adj close` additionally folds in dividends.
  * The files were stitched from different download vintages: some tickers
    (e.g. AAPL, AMZN) have a fake split-sized jump on 2020-07-06. Anything
    spanning that date must drop/flag those rows (see `flag_stitch_jumps`).
"""

import os
import zipfile

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PRICE_ZIP = os.path.join(ROOT, "data", "raw", "full_history.zip")
SECURITIES = os.path.join(ROOT, "data", "ref", "securities_2016.csv")

NUMERIC_FEATURES = [
    "past_1_days_return",
    "past_5_days_return",
    "past_10_days_return",
    "mean_return_20d",
    "volatility_5d",
    "volatility_20d",
    "relative_volume_5d",
    "close_position",
    "market_return_1d",
]
TARGET = "target_1_days_return"


def load_prices(tickers, start=None, end=None, zip_path=PRICE_ZIP):
    """Return a long DataFrame [symbol, date, open, high, low, close, adj_close, volume]."""
    wanted = {t.upper() for t in tickers}
    frames, missing = [], set(wanted)
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            n = info.filename
            if n.startswith("__MACOSX") or not n.lower().endswith(".csv"):
                continue
            sym = os.path.splitext(os.path.basename(n))[0].upper()
            if sym not in wanted:
                continue
            with z.open(info) as f:
                df = pd.read_csv(f)
            df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
            df["symbol"] = sym
            frames.append(df)
            missing.discard(sym)
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    if start is not None:
        out = out[out["date"] >= pd.Timestamp(start)]
    if end is not None:
        out = out[out["date"] <= pd.Timestamp(end)]
    out = (out.drop_duplicates(["symbol", "date"])
              .sort_values(["symbol", "date"]).reset_index(drop=True))
    cols = ["symbol", "date", "open", "high", "low", "close", "adj_close", "volume"]
    return out[cols], sorted(missing)


def flag_stitch_jumps(df, up=0.8, down=-0.45):
    """Mark rows whose close-to-close move is split-sized (likely a data artefact)."""
    r = df.groupby("symbol")["close"].pct_change(fill_method=None)
    return (r > up) | (r < down)


def build_features(df, securities_path=SECURITIES):
    """Exact port of the feature engineering in the old ml_final_project.py."""
    sec = pd.read_csv(securities_path)[["symbol", "sector"]]
    df = df.merge(sec, on="symbol", how="left")
    df["sector"] = df["sector"].fillna("Unknown")
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    g = df.groupby("symbol")

    df["return_1d"] = g["close"].transform(lambda x: np.log(x / x.shift(1)))
    df[TARGET] = g["close"].shift(-1) / df["close"] - 1
    df["target_close_next_1d"] = g["close"].shift(-1)

    for days in [1, 2, 3, 5, 10]:
        df[f"past_{days}_days_return"] = df["close"] / g["close"].shift(days) - 1

    for w in [5, 10, 20]:
        df[f"mean_return_{w}d"] = g["return_1d"].transform(
            lambda x: x.rolling(w, min_periods=w).mean().shift(1))
        df[f"volatility_{w}d"] = g["return_1d"].transform(
            lambda x: x.rolling(w, min_periods=w).std().shift(1))

    df["log_volume"] = np.log1p(df["volume"])
    df["volume_change_1d"] = g["log_volume"].diff()
    df["volume_mean_5d"] = g["log_volume"].transform(
        lambda x: x.rolling(5, min_periods=5).mean().shift(1))
    df["relative_volume_5d"] = df["log_volume"] - df["volume_mean_5d"]

    df["high_low_range"] = (df["high"] - df["low"]) / df["close"]
    df["close_open_return"] = np.log(df["close"] / df["open"])
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    df["close_position"] = (df["close"] - df["low"]) / rng

    df["market_return_1d"] = df.groupby("date")["return_1d"].transform("mean")

    sector_daily = (df.groupby(["sector", "date"], as_index=False)["return_1d"].mean()
                      .rename(columns={"return_1d": "sector_return_1d"})
                      .sort_values(["sector", "date"]))
    for w in [5, 10, 20]:
        sector_daily[f"sector_mean_return_{w}d"] = (
            sector_daily.groupby("sector")["sector_return_1d"]
            .transform(lambda x: x.rolling(w, min_periods=w).mean().shift(1)))
    df = df.merge(sector_daily.drop(columns="sector_return_1d"),
                  on=["sector", "date"], how="left")

    needed = NUMERIC_FEATURES + ["sector", TARGET, "sector_mean_return_5d",
                                 "sector_mean_return_10d", "sector_mean_return_20d"]
    return df.dropna(subset=needed).copy()
