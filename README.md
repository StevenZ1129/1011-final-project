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
| 11. span-transfer quarter audit | `src/audit_pool_quarters.py` | `outputs/span_transfer/pool_quarter_audit.csv` |
| 12. span-transfer training (dev) | `src/run_span_transfer.py` | `outputs/span_transfer/dev/` |
| 13. span-transfer analysis | `src/analyze_span_transfer.py` | `outputs/span_transfer/dev/analysis/` |
| 14. MLP learning-curve diagnostics (dev) | `src/diagnose_mlp_learning_curves.py` | `outputs/mlp_training_diagnostic/` |
| 15. same-subset Ridge comparison (dev) | `src/run_ridge_subset_diagnostic.py` | `outputs/ridge_subset_diagnostic/` |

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

## Span-transfer: training and initial analysis completed

Compare how different periods of P transfer to D (2018). The 509,957-row pool is grouped by feature date into 20 quarters, 2012Q1–2016Q4. Each quarter supplies 20,000 distinct rows sampled without replacement, with a 20,000-row uniform sample from all P as the control. Seeds 0–4 give 105 completed fits. Each fit uses a fixed subset; 20,000 rows are about 3.92% of P.

Reuse B's MLP and training/evaluation functions from `src/run_selection.py`: 35→64→32→1, Adam, learning rate 0.001, weight decay 1e-5, 3,000 updates, batch size 512. Each fit starts with fresh weights and optimizer state. The same seed controls paired sampling and initialization. Training batches follow B's sampling with replacement; scaling is fitted on all P. No R gradients or subset reselection are used. Evaluate only on D; T is not used. Existing panel purging is preserved, without additional purging of labels crossing internal quarter boundaries.

Run from the repository root:

```bash
python3 -I src/audit_pool_quarters.py
python3 -I src/run_span_transfer.py
python3 -I src/analyze_span_transfer.py
```

| training data | D-MSE (mean ± SD, 5 seeds) | MSE difference vs all-P random | paired wins |
|---|---|---|---|
| all-P random | 2.8773 ± 0.0354 | — | — |
| 2015Q3 | 2.8417 ± 0.0221 | −0.0356 | 5/5 |
| 2016Q4 (most recent) | 3.0734 ± 0.0850 | +0.1961 | 0/5 |

Nineteen of 20 quarters have higher mean MSE than all-P random. The 2015Q3 mean is about 1.24% lower, but MAE is about 0.002556 higher. Buckets defined by the control's absolute errors show that gains on its highest-error 10% offset deterioration on small-error examples. Six months improve and six worsen. Predict-zero MSE is 2.4906, better than these MLPs. Results do not support a simple recency trend or establish predictive skill or uniformly better temporal robustness.

Four figures and analysis tables are in `outputs/span_transfer/dev/analysis/`:

| figure | content |
|---|---|
| `fig_quarter_performance.png` | quarterly MSE, variation across seeds, all-P and predict-zero controls |
| `fig_quarter_characteristics.png` | exploratory relationships between cohort characteristics and performance |
| `fig_focus_errors_and_months.png` | 2015Q3 error quantiles and monthly differences |
| `fig_error_contributions.png` | control-error bucket contributions to MSE/MAE differences |

The quarter audit is `outputs/span_transfer/pool_quarter_audit.csv`. Training summaries and paired comparisons are in `outputs/span_transfer/dev/summary_by_cohort.csv` and `paired_vs_all_P_random.csv`. The analysis directory includes `quarter_characteristics_and_performance.csv`, `descriptive_correlations.csv`, monthly differences, and error-contribution tables.

Quarter correlations and the post-hoc choice of 2015Q3 are exploratory dev-set diagnostics, not confirmation of a transfer mechanism. Across-seed SD is not a confidence interval for temporal generalization. The planned domain-classifier AUC against the 2017 reference period and distribution-matching selection are not implemented. The 20,000-row budget is not B's 5%/10%/20% budget, so those results are not directly budget-matched comparisons.

## Learner diagnostics: MLP curves and same-subset Ridge comparison completed

Both diagnostics reuse the five saved all-P random subsets, with 20,000 rows each, B's features and sector encoding, and scaling fitted only on P. Evaluate only on D (2018); neither R nor T is evaluated.

MLP diagnostics comprise two weight decays (1e-5 and 1e-3) across five seeds, or 10 fits, with observations/checkpoints at updates 0, 100, 300, 500, 1,000, 2,000 and 3,000. Original-configuration predictions at update 3,000 exactly reproduce the old results for all five seeds. Mean training MSE falls from 1.976197 at update 100 to 1.586262 at update 3,000, while mean D-MSE rises from 2.499177 to 2.877336, indicating overfitting. Stronger regularization improves final D-MSE for every paired seed, but its mean of 2.821172 still does not beat zero prediction. Update 0 is an untrained random MLP, not the zero baseline.

Ridge uses the same subsets and inputs, an intercept, and fixed alphas of 1, 100 and 10000: 15 deterministic fits. Comparisons read the saved original-configuration MLP predictions at updates 100 and 3,000 without retraining the MLP. Ridge alpha is not numerically comparable with Adam weight decay.

| configuration | mean D-MSE | D-MSE SD | mean daily IC |
|---|---:|---:|---:|
| zero prediction | 2.490559 | — | — |
| Ridge, alpha=10000 | 2.493981 | 0.001269 | -0.008401 |
| MLP, 100 updates (weight decay 1e-5) | 2.499177 | 0.004649 | -0.004044 |
| Ridge, alpha=100 | 2.499851 | 0.002451 | -0.007109 |
| Ridge, alpha=1 | 2.500649 | 0.002389 | -0.006842 |
| MLP, 3,000 updates (weight decay 1e-5) | 2.877336 | 0.035423 | 0.001131 |

Each model's MSE weights all D stock-days equally, then the five results are averaged. SD describes variation across seeds/subsets, not a confidence interval for temporal generalization. Ridge seeds identify different subsets only; zero prediction has one result and no applicable SD or IC.

Restricting fitting reduces error, but none of the checked configurations beats zero prediction in mean D-MSE; Ridge with alpha=10000 also loses to zero on all five subsets. The original 105 span-transfer fits are retained. Their quarter differences describe relative dev performance under the current learner/configuration, not universal transfer value of a quarter. No wholesale learner replacement or quarter rerun has been performed; the R domain-classifier AUC and distribution-matching selector remain unimplemented. All new findings are exploratory on D, without new locked-test confirmation.

See the [learner diagnostic record (Chinese)](reports/learner_diagnostic_summary.md) for full settings, results and limitations. Completed outputs:

| diagnostic | tables | figures |
|---|---|---|
| MLP (10 fits) | [curve summary](outputs/mlp_training_diagnostic/dev_20261209T164743_619512Z/learning_curve_summary.csv) | [learning curves](outputs/mlp_training_diagnostic/dev_20261209T164743_619512Z/fig_learning_curves.png), [generalization gap](outputs/mlp_training_diagnostic/dev_20261209T164743_619512Z/fig_generalization_gap.png) |
| Ridge (15 fits) | [summary](outputs/ridge_subset_diagnostic/dev_20261210T161751_369719Z/summary.csv), [paired differences](outputs/ridge_subset_diagnostic/dev_20261210T161751_369719Z/paired_MSE_differences.csv) | [model comparison](outputs/ridge_subset_diagnostic/dev_20261210T161751_369719Z/fig_ridge_vs_mlp.png) |
