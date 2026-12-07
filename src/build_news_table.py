"""
Build one clean headline table from the two FNSPID news files.

Steps (all decisions come from the audit, see outputs/audit/):
  * keep rows whose ticker is in the universe and whose date is in [start, end]
  * timestamps are date-only for >99.5% of rows, so we keep only the calendar date
  * de-duplicate across files by URL, then by (ticker, date, normalised title)
  * flag "list" headlines: the same normalised title attached to >= 5 tickers
    (e.g. "71 Biggest Movers From Friday") -- these say little about one firm

Output: data/interim/news_headlines.parquet with columns
  symbol, date, title, title_norm, publisher, source, has_article, is_list
"""

import argparse
import os
import re

import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RAW = os.path.join(ROOT, "data", "raw")
FILES = {"benzinga_etc": "All_external.csv", "nasdaq": "nasdaq_exteral_data.csv"}


def normalise(title):
    t = title.fillna("").str.lower()
    t = t.str.replace(r"[^a-z0-9$%. ]+", " ", regex=True)
    return t.str.replace(r"\s+", " ", regex=True).str.strip()


def read_file(path, source, tickers, start, end, chunksize):
    header = pd.read_csv(path, nrows=0).columns
    cols = [c for c in ["Date", "Article_title", "Stock_symbol", "Url", "Publisher",
                        "Article"] if c in header]
    parts = []
    for chunk in pd.read_csv(path, usecols=cols, chunksize=chunksize, dtype=str,
                             on_bad_lines="skip"):
        sym = chunk["Stock_symbol"].str.strip().str.upper()
        date = pd.to_datetime(chunk["Date"].str[:10], errors="coerce")
        ok = sym.isin(tickers) & date.between(start, end) & chunk["Article_title"].notna()
        if not ok.any():
            continue
        c = chunk[ok]
        parts.append(pd.DataFrame({
            "symbol": sym[ok].to_numpy(),
            "date": date[ok].to_numpy(),
            "title": c["Article_title"].str.strip().to_numpy(),
            "url": c["Url"].fillna("").to_numpy(),
            "publisher": c["Publisher"].fillna("").to_numpy() if "Publisher" in c else "",
            "has_article": (c["Article"].fillna("").str.len() > 50).to_numpy()
            if "Article" in c else False,
            "source": source,
        }))
        print(f"  {source}: kept {sum(len(p) for p in parts):,}", end="\r", flush=True)
    print()
    return pd.concat(parts, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", default=os.path.join(ROOT, "data", "ref", "tickers_2016.txt"))
    ap.add_argument("--start", default="2010-11-01")
    ap.add_argument("--end", default="2020-12-31")
    ap.add_argument("--chunksize", type=int, default=100_000)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "interim",
                                                  "news_headlines.parquet"))
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.tickers) as f:
        tickers = {l.strip().upper() for l in f if l.strip()}

    # Nasdaq first so that, for URLs present in both files, we keep the row that
    # may carry article text.
    frames = [read_file(os.path.join(RAW, FILES[s]), s, tickers,
                        pd.Timestamp(args.start), pd.Timestamp(args.end), args.chunksize)
              for s in ["nasdaq", "benzinga_etc"]]
    news = pd.concat(frames, ignore_index=True)
    n0 = len(news)

    has_url = news["url"] != ""
    news = pd.concat([news[has_url].drop_duplicates(["symbol", "url"]), news[~has_url]])
    n_url = len(news)
    news["title_norm"] = normalise(news["title"])
    news = news[news["title_norm"].str.len() > 0]
    news = news.drop_duplicates(["symbol", "date", "title_norm"])
    n_title = len(news)

    fanout = news.groupby("title_norm")["symbol"].nunique()
    news["is_list"] = news["title_norm"].map(fanout).ge(5)

    news = news.sort_values(["symbol", "date"]).reset_index(drop=True)
    news.drop(columns="url").to_parquet(args.out, index=False)

    print(f"rows in universe/date range : {n0:,}")
    print(f"after URL de-dup            : {n_url:,}")
    print(f"after (ticker,date,title)   : {n_title:,}")
    print(f"list headlines (>=5 tickers): {int(news['is_list'].sum()):,} "
          f"({news['is_list'].mean():.1%})")
    print(f"unique titles to score      : {news['title_norm'].nunique():,}")
    print(news.groupby(news['date'].dt.year).agg(rows=("symbol", "size"),
                                                 tickers=("symbol", "nunique"),
                                                 list_share=("is_list", "mean"))
          .to_string())
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
