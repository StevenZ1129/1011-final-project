# Reference-Based Training Data Selection under Temporal Shift

Fundamentals of NLP final project. Testbed: FNSPID financial news + daily prices,
predicting next-day (market-adjusted) stock returns for the end-2016 S&P 500 universe.

[中文版 README](README_zh.md)

## Data (not in the repo)

| what | where | used by |
|---|---|---|
| FNSPID news + prices (~29 GB) | <https://huggingface.co/datasets/Zihan1004/FNSPID> → `data/raw/` (`All_external.csv`, `nasdaq_exteral_data.csv`, `full_history.zip`) | everything |
| Loughran-McDonald Master Dictionary 1993-2025 (CSV) | <https://sraf.nd.edu/loughranmcdonald-master-dictionary/> → `data/ref/LM_MasterDictionary_1993-2025.csv` | `score_headlines.py` |
| S&P 500 constituents (Wikipedia, revision of 2016-12-30 and current) | already in `data/ref/` | `make_universe.py` |

Python 3.13 with pandas, numpy, scikit-learn, scipy, pyarrow, matplotlib, torch;
`transformers` for FinBERT. The scripts that need torch/transformers were run with
`.venv/bin/python` (a venv created with `--system-site-packages` + `pip install transformers`).
Run scripts with `python -I` when they read the downloaded data.

## Pipeline

| step | script | output |
|---|---|---|
| 0. data audit | `src/fnspid_audit.py` | `outputs/audit/` |
| 1. universe + sectors | `src/make_universe.py` | `data/ref/securities_2016.csv` |
| 2. reproduce the earlier classical-ML project on FNSPID | `src/reproduce_ml_project.py` (features in `src/price_features.py`) | `outputs/reproduction/` |
| 3. clean headline table (dedup, list headlines) | `src/build_news_table.py` | `data/interim/news_headlines.parquet` |
| 4. LM + FinBERT headline scores | `src/score_headlines.py` | `data/interim/headline_scores.parquet` |
| 5. stock-day news features (one-day lag rule) | `src/news_features.py` | `data/interim/news_features_{lag,same}.parquet` |
| 6. do text features matter? | `src/news_ablation.py`, `src/news_diagnostics.py` | `outputs/news_ablation/` |
| 7. P/R/D/T panel | `src/build_panel.py` | `data/interim/panel.parquet` |
| 8. GLISTER vs random, reference-window sensitivity | `src/run_selection.py`, `src/analyze_selection.py` | `outputs/selection/dev/` |
| 9. coverage interventions (dev) | `src/run_interventions.py`, `src/analyze_interventions.py` | `outputs/interventions/dev/` |
| 10. locked test, pre-registered comparisons | `src/run_interventions.py --final-test`, `src/evaluate_preregistered.py` | `outputs/interventions/final_test/` |

## Splits

P (candidate pool) 2012-2016 · R (reference) 2017, quarters Q1-Q4 · D (dev) 2018 ·
T (locked test) 2019. The last trading day of each block is purged.
T was evaluated once, after `outputs/interventions/PREREGISTRATION.md` was written;
its SHA-256 is recorded in `outputs/interventions/final_test/config.json`.

## Data caveats found in the audit

- >99.5% of FNSPID news timestamps are date-only → news dated *d* is used from the
  first trading day strictly after *d*.
- The two news files overlap (~549k URLs); ~14% of rows are multi-ticker "list" headlines.
- Price files are stitched from different vintages (fake split-sized jumps, e.g. 2020-07-06);
  2010-2019 is clean apart from a handful of rows that are dropped.
- 73 of the 505 end-2016 constituents have no FNSPID price file (survivorship).
