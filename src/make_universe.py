"""
Build the stock universe + GICS sectors from Wikipedia's "List of S&P 500 companies".

The old ML project used Kaggle's NYSE `securities.csv` (505 companies), which is a
scrape of this same Wikipedia table around the end of 2016. We take the Wikipedia
revision closest to 2016-12-31 (revid 757478916, 2016-12-30) so the universe and
sector labels match the old project, plus the current table for later use.

Inputs (already downloaded by hand into data/ref/):
  wiki_sp500_2016-12-31.html   https://en.wikipedia.org/w/index.php?oldid=757478916
  wiki_sp500_current.html      https://en.wikipedia.org/wiki/List_of_S%26P_500_companies
Outputs:
  data/ref/securities_2016.csv, data/ref/securities_current.csv,
  data/ref/tickers_2016.txt
"""

import os

import pandas as pd

REF = os.path.join(os.path.dirname(__file__), "..", "data", "ref")


def load(name, rename):
    t = pd.read_html(os.path.join(REF, name), flavor="lxml")[0]
    t = t.rename(columns=rename)[list(rename.values())]
    t["symbol"] = t["symbol"].astype(str).str.strip().str.upper()
    return t


def main():
    old = load("wiki_sp500_2016-12-31.html", {
        "Ticker symbol": "symbol", "Security": "security", "GICS Sector": "sector",
        "GICS Sub Industry": "sub_industry", "Date first added": "date_first_added",
        "CIK": "cik"})
    cur = load("wiki_sp500_current.html", {
        "Symbol": "symbol", "Security": "security", "GICS Sector": "sector",
        "GICS Sub-Industry": "sub_industry", "Date added": "date_first_added",
        "CIK": "cik"})
    old.to_csv(os.path.join(REF, "securities_2016.csv"), index=False)
    cur.to_csv(os.path.join(REF, "securities_current.csv"), index=False)
    with open(os.path.join(REF, "tickers_2016.txt"), "w") as f:
        f.write("\n".join(old["symbol"]) + "\n")
    print(f"2016 list: {len(old)} rows, sectors: {old['sector'].value_counts().to_dict()}")
    print(f"current list: {len(cur)} rows; overlap with 2016: "
          f"{len(set(old.symbol) & set(cur.symbol))}")


if __name__ == "__main__":
    main()
