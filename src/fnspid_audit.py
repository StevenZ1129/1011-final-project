"""
FNSPID data audit.

Answers, before any modelling:
  1. How much news exists per year, and for how many tickers?
  2. What fraction of trading stock-days actually have news?
  3. How precise and how trustworthy are the timestamps (date-only? time-zone shift?)
  4. How much duplication / multi-ticker "list" headlines are there?
  5. Is the price data clean enough to rebuild the old feature set?

Expected inputs (from https://huggingface.co/datasets/Zihan1004/FNSPID):
  Stock_news/All_external.csv           (~5.7 GB, mostly titles only, e.g. Benzinga)
  Stock_news/nasdaq_exteral_data.csv    (~23 GB, includes article text)
  Stock_price/full_history.zip          (~0.6 GB, one CSV per ticker:
                                          date,volume,open,high,low,close,adj close)

Example:
  python fnspid_audit.py \
      --news data/All_external.csv data/nasdaq_exteral_data.csv \
      --prices data/full_history.zip \
      --years 2010 2023 --out audit_out

Quick dry run on the first 2M rows of each news file:
  python fnspid_audit.py --news ... --prices ... --max-rows 2000000
"""

import argparse
import os
import re
import zipfile

import numpy as np
import pandas as pd

NEWS_COLS = ["Date", "Article_title", "Stock_symbol", "Url", "Publisher", "Article"]

# Headlines whose wording pins down the US/Eastern time of day they were written.
# Used to check whether the stored "UTC" timestamps are really UTC.
SESSION_PATTERNS = {
    "pre-market": (re.compile(r"pre-?market", re.I), 8),     # expected ~4:00-9:30 ET
    "mid-day": (re.compile(r"mid-?day", re.I), 12),           # expected ~11:00-14:00 ET
    "after-hours": (re.compile(r"after-?hours", re.I), 17),   # expected ~16:00-20:00 ET
}


def hash_series(s):
    return pd.util.hash_pandas_object(s.fillna(""), index=False).to_numpy()


# --------------------------------------------------------------------------- news

def audit_news_file(path, chunksize, max_rows, tickers):
    name = os.path.basename(path)
    header = pd.read_csv(path, nrows=0).columns
    usecols = [c for c in NEWS_COLS if c in header]
    has_article = "Article" in usecols

    year_rows, year_tickers = [], []
    stock_day_counts = []
    hour_counts = np.zeros(24, dtype=np.int64)
    session_hours = {k: np.zeros(24, dtype=np.int64) for k in SESSION_PATTERNS}
    url_hashes, title_ticker_pairs = [], []
    publishers = pd.Series(dtype=np.int64)

    n_total = n_no_ticker = n_bad_date = n_midnight = n_round_hour = 0
    n_with_article = n_weekend = 0

    reader = pd.read_csv(path, usecols=usecols, chunksize=chunksize,
                         dtype=str, on_bad_lines="skip", engine="c")
    for chunk in reader:
        if max_rows and n_total >= max_rows:
            break
        n_total += len(chunk)

        ts = pd.to_datetime(chunk["Date"].str.replace(" UTC", "", regex=False),
                            errors="coerce")
        n_bad_date += int(ts.isna().sum())
        sym = chunk["Stock_symbol"].str.strip().str.upper()
        n_no_ticker += int(sym.isna().sum())

        ok = ts.notna() & sym.notna()
        if tickers is not None:
            ok &= sym.isin(tickers)
        c = pd.DataFrame({"ts": ts[ok], "sym": sym[ok],
                          "title": chunk.loc[ok, "Article_title"]})
        if has_article:
            n_with_article += int(chunk.loc[ok, "Article"].fillna("").str.len().gt(50).sum())
        if "Publisher" in chunk:
            publishers = publishers.add(chunk.loc[ok, "Publisher"].fillna("<none>")
                                        .value_counts(), fill_value=0)

        # timestamp granularity
        t = c["ts"]
        midnight = (t.dt.hour == 0) & (t.dt.minute == 0) & (t.dt.second == 0)
        n_midnight += int(midnight.sum())
        n_round_hour += int(((t.dt.minute == 0) & (t.dt.second == 0)).sum())
        n_weekend += int((t.dt.dayofweek >= 5).sum())
        timed = t[~midnight]
        hour_counts += np.bincount(timed.dt.hour, minlength=24)
        for key, (pat, _) in SESSION_PATTERNS.items():
            m = c["title"].fillna("").str.contains(pat) & ~midnight
            session_hours[key] += np.bincount(t[m].dt.hour, minlength=24)

        # coverage
        c["year"] = t.dt.year
        c["date"] = t.dt.normalize()
        year_rows.append(c.groupby("year").size())
        year_tickers.append(c[["year", "sym"]].drop_duplicates())
        stock_day_counts.append(c.groupby(["sym", "date"]).size().rename("n"))

        # duplication
        if "Url" in chunk:
            url_hashes.append(hash_series(chunk.loc[ok, "Url"]))
        title_ticker_pairs.append(pd.DataFrame({
            "title_h": hash_series(c["title"].str.lower().str.strip()),
            "sym": c["sym"].to_numpy()}))

        print(f"  [{name}] {n_total:,} rows read", end="\r", flush=True)
    print()

    per_year = pd.concat(year_rows).groupby(level=0).sum().rename("news_rows").to_frame()
    yt = pd.concat(year_tickers).drop_duplicates()
    per_year["tickers_with_news"] = yt.groupby("year").size()
    per_year.index = per_year.index.astype(int)

    tt = pd.concat(title_ticker_pairs)
    fanout = tt.drop_duplicates().groupby("title_h").size()
    dup_title_ticker = len(tt) - len(tt.drop_duplicates())

    n_kept = int(per_year["news_rows"].sum())
    summary = {
        "file": name,
        "rows_read": n_total,
        "rows_bad_date": n_bad_date,
        "rows_no_ticker": n_no_ticker,
        "rows_kept": n_kept,
        "share_with_article_text": n_with_article / max(n_kept, 1) if has_article else np.nan,
        "share_time_exactly_midnight": n_midnight / max(n_kept, 1),
        "share_time_on_the_hour": n_round_hour / max(n_kept, 1),
        "share_on_weekend": n_weekend / max(n_kept, 1),
        "duplicate_title_ticker_rows": dup_title_ticker,
        "titles_on_>=5_tickers": int((fanout >= 5).sum()),
        "rows_from_titles_on_>=5_tickers": int(fanout[fanout >= 5].sum()),
    }
    sday = pd.concat(stock_day_counts).groupby(level=[0, 1]).sum()
    return dict(summary=summary, per_year=per_year, stock_days=sday,
                hours=hour_counts, session_hours=session_hours,
                url_hashes=np.unique(np.concatenate(url_hashes)) if url_hashes else None,
                publishers=publishers.sort_values(ascending=False))


# -------------------------------------------------------------------------- prices

def iter_price_frames(path):
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                n = info.filename
                if n.startswith("__MACOSX") or not n.lower().endswith(".csv"):
                    continue
                with z.open(info) as f:
                    yield os.path.splitext(os.path.basename(n))[0].upper(), pd.read_csv(f)
    else:
        for n in sorted(os.listdir(path)):
            if n.lower().endswith(".csv"):
                yield os.path.splitext(n)[0].upper(), pd.read_csv(os.path.join(path, n))


def audit_prices(path, years, tickers):
    rows, trading_days, jumps = [], [], []
    for sym, df in iter_price_frames(path):
        if tickers is not None and sym not in tickers:
            continue
        df.columns = [c.strip().lower() for c in df.columns]
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"]).sort_values("date")
        n_dup = int(df["date"].duplicated().sum())
        df = df.drop_duplicates("date")
        in_range = df[df["date"].dt.year.between(*years)]
        ret = df["adj close"].pct_change()
        # Suspicious one-day moves (split-sized). Many falling on the same date across
        # tickers means the price files were stitched from different vintages there.
        big = df.loc[(ret > 0.8) | (ret < -0.45), ["date"]].assign(
            sym=sym, ret=ret[(ret > 0.8) | (ret < -0.45)])
        jumps.append(big)
        price_cols = ["open", "high", "low", "close", "adj close"]
        rows.append({
            "ticker": sym,
            "first_date": df["date"].min(), "last_date": df["date"].max(),
            "rows": len(df), "rows_in_years": len(in_range),
            "duplicate_dates": n_dup,
            "missing_values": int(df[price_cols + ["volume"]].isna().sum().sum()),
            "nonpositive_prices": int((df[price_cols] <= 0).sum().sum()),
            "high_below_low": int((df["high"] < df["low"]).sum()),
            "zero_volume_days": int((df["volume"] == 0).sum()),
            "split_sized_jumps": len(big),
            "split_sized_jumps_in_years": int(big["date"].dt.year.between(*years).sum()),
            "max_gap_days": int(df["date"].diff().dt.days.max()) if len(df) > 1 else 0,
            # close is split-adjusted (Yahoo convention); adj close also folds in dividends.
            "adj_close_ratio_first": float(df["adj close"].iloc[0] / df["close"].iloc[0])
            if len(df) else np.nan,
        })
        trading_days.append(in_range[["date"]].assign(sym=sym))
    prices = pd.DataFrame(rows)
    td = pd.concat(trading_days, ignore_index=True) if trading_days else \
        pd.DataFrame(columns=["date", "sym"])
    jumps = pd.concat(jumps, ignore_index=True) if jumps else \
        pd.DataFrame(columns=["date", "sym", "ret"])
    return prices, td, jumps


# ------------------------------------------------------------------------ coverage

def stock_day_coverage(trading_days, stock_days):
    """Map each news (ticker, calendar date) to the first trading day >= that date
    (weekend/holiday news rolls forward), then measure what share of trading
    stock-days have >= 1 news item. Uses calendar dates only, so it does not depend
    on the time-zone question."""
    news = stock_days.reset_index()
    news.columns = ["sym", "date", "n"]
    td = trading_days.sort_values("date")
    news = news.sort_values("date")
    mapped = pd.merge_asof(news, td.rename(columns={"date": "tday"}),
                           left_on="date", right_on="tday", by="sym",
                           direction="forward")
    mapped = mapped.dropna(subset=["tday"]).groupby(["sym", "tday"])["n"].sum()

    panel = td.set_index(["sym", "date"])
    panel["n_news"] = mapped.reindex(panel.index).fillna(0).to_numpy()
    panel = panel.reset_index()
    panel["year"] = panel["date"].dt.year
    g = panel.groupby("year")
    out = pd.DataFrame({
        "tickers_with_prices": g["sym"].nunique(),
        "stock_days": g.size(),
        "stock_days_with_news": g["n_news"].apply(lambda s: int((s > 0).sum())),
    })
    out["share_with_news"] = out["stock_days_with_news"] / out["stock_days"]
    out["median_news_per_news_day"] = g["n_news"].apply(lambda s: s[s > 0].median())
    share = panel.assign(has=panel["n_news"] > 0).groupby(["year", "sym"])["has"].mean()
    out["tickers_with_news_on_>=20pct_days"] = (share >= 0.2).groupby(level=0).sum()
    return out


# ---------------------------------------------------------------------------- main

def implied_offsets(session_hours):
    rows = []
    for key, (_, expected_et) in SESSION_PATTERNS.items():
        h = session_hours[key]
        n = int(h.sum())
        if n == 0:
            rows.append({"headline_type": key, "n": 0})
            continue
        mode = int(np.argmax(h))
        rows.append({"headline_type": key, "n": n, "most_common_stored_hour": mode,
                     "expected_ET_hour": expected_et,
                     "implied_hours_to_add_for_ET": expected_et - mode})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--news", nargs="+", required=True)
    ap.add_argument("--prices", required=True, help="full_history.zip or a folder of CSVs")
    ap.add_argument("--years", nargs=2, type=int, default=[2009, 2023])
    ap.add_argument("--tickers", help="optional text file, one ticker per line "
                                      "(e.g. S&P 500 constituents)")
    ap.add_argument("--out", default="audit_out")
    ap.add_argument("--chunksize", type=int, default=100_000,
                    help="rows per chunk; the nasdaq file carries full article text, "
                         "so keep this <=100k to stay within a few GB of RAM")
    ap.add_argument("--max-rows", type=int, default=0, help="per news file; 0 = all")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    tickers = None
    if args.tickers:
        with open(args.tickers) as f:
            tickers = {l.strip().upper() for l in f if l.strip()}
        print(f"Restricting to {len(tickers)} tickers")

    pd.set_option("display.width", 200, "display.max_columns", 30)

    results = []
    for p in args.news:
        print(f"Reading news: {p}")
        results.append(audit_news_file(p, args.chunksize, args.max_rows, tickers))

    print(f"Reading prices: {args.prices}")
    prices, trading_days, jumps = audit_prices(args.prices, args.years, tickers)
    prices.to_csv(os.path.join(args.out, "price_by_ticker.csv"), index=False)
    jumps.to_csv(os.path.join(args.out, "price_split_sized_jumps.csv"), index=False)

    # ---- combine news files
    summary = pd.DataFrame([r["summary"] for r in results])
    per_year = pd.concat({r["summary"]["file"]: r["per_year"] for r in results}, axis=1)
    all_stock_days = pd.concat([r["stock_days"] for r in results]).groupby(level=[0, 1]).sum()
    hours = sum(r["hours"] for r in results)
    sess = {k: sum(r["session_hours"][k] for r in results) for k in SESSION_PATTERNS}

    url_sets = [r["url_hashes"] for r in results if r["url_hashes"] is not None]
    if len(url_sets) == 2:
        summary.loc[:, "url_overlap_between_files"] = len(np.intersect1d(*url_sets))

    coverage = stock_day_coverage(trading_days, all_stock_days)
    coverage = coverage[coverage.index.to_series().between(*args.years)]
    offsets = implied_offsets(sess)

    summary.to_csv(os.path.join(args.out, "news_summary.csv"), index=False)
    per_year.to_csv(os.path.join(args.out, "news_by_year.csv"))
    coverage.to_csv(os.path.join(args.out, "stock_day_coverage_by_year.csv"))
    offsets.to_csv(os.path.join(args.out, "timezone_check.csv"), index=False)
    pd.Series(hours, name="rows").rename_axis("stored_hour") \
        .to_csv(os.path.join(args.out, "stored_hour_histogram.csv"))
    for r in results:
        r["publishers"].head(30).rename("rows").to_csv(
            os.path.join(args.out, f"top_publishers_{r['summary']['file']}.csv"))

    # ---- report
    print("\n=== 1. News files ===")
    print(summary.T.to_string(header=False))
    print("\n=== 2. News rows / tickers with news, by year ===")
    print(per_year.fillna(0).astype(int).to_string())
    print(f"\n=== 3. Stock-day coverage {args.years[0]}-{args.years[1]} "
          "(news rolled forward to next trading day) ===")
    print(coverage.to_string(float_format=lambda x: f"{x:.3f}"))
    print("\n=== 4. Timestamp check ===")
    print("Stored-hour histogram (non-midnight rows):")
    print("  " + " ".join(f"{h:02d}:{c}" for h, c in enumerate(hours) if c))
    print("Session-worded headlines -> implied offset to US/Eastern:")
    print(offsets.to_string(index=False))
    print("  If the implied offset is not ~-4/-5 (true UTC) the 'UTC' label is wrong;"
          " use the implied offset when applying the 16:00 ET cutoff.")
    print("\n=== 5. Prices ===")
    print(f"tickers: {len(prices)}, with rows in {args.years}: "
          f"{int((prices['rows_in_years'] > 0).sum())}")
    for col in ["duplicate_dates", "missing_values", "nonpositive_prices", "high_below_low",
                "zero_volume_days", "split_sized_jumps", "split_sized_jumps_in_years"]:
        print(f"  tickers with {col}>0: {int((prices[col] > 0).sum())}")
    if len(jumps):
        print("  dates with the most split-sized jumps (stitching points?):")
        print(jumps["date"].value_counts().head(8).to_string())
    print(f"  tickers where adj close != close on first day: "
          f"{int((prices['adj_close_ratio_first'].sub(1).abs() > 1e-6).sum())}")
    print(f"\nAll tables written to {os.path.abspath(args.out)}/")


if __name__ == "__main__":
    main()
