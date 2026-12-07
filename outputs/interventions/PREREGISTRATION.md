# Pre-registered comparisons for the locked 2019 test set (T)

Written 2026-12-05, **before** any model was evaluated on 2019. All design choices
(features, MLP, 3000 x 512 updates, budgets, reference = 2017 FY, Taylor eta = 0.05,
strata = year x vol20 quintile, seeds 0-4) are frozen as in
`outputs/interventions/dev/config.json`. The test run is
`python -I src/run_interventions.py --final-test` and is executed **once**.
Its config records the SHA-256 of this file.

## Data
- Train pool P = 2012-2016, reference R = 2017 (all quarters), test T = 2019
  (market-adjusted next-day return, %, purged boundary rows), 2018 (D) unused here.

## Hypotheses (one family, Holm-corrected, alpha = 0.05, two-sided)
Unit of analysis: paired difference in T-MSE between two methods with the same seed
(n = 5 seeds). Test: paired t-test (df = 4). Reported with 95% CI and win count.

| id | comparison | budgets | expectation from D |
|----|-----------|---------|--------------------|
| H1a-c | glister − random | 5%, 10%, 20% | > 0 (GLISTER worse) |
| H2a-c | glister_norm − glister | 5%, 10%, 20% | < 0 at 5% and 10%, ~0 at 20% |
| H3 | glister_norm_strat − random | 5% | < 0 (the only method that beat random on D) |

7 tests in total.

## Secondary (descriptive, no significance claims)
- Same comparisons on worst-month MSE, MAE, mean daily Spearman IC, MSE on news days.
- Coverage of selected subsets (mean |y|, vol20, top-20 symbol share, cluster HHI).
- All methods vs the predict-zero baseline on T.
- All other method/budget pairs in the grid are reported as descriptive only.

## What would count as confirmation
- H1: Holm-adjusted p < 0.05 with GLISTER worse at a budget.
- H2: Holm-adjusted p < 0.05 with normalisation better at a budget.
- H3: Holm-adjusted p < 0.05 with glister_norm_strat better than random at 5%.
A non-significant H3 will be reported as "the 5% improvement seen on D did not
replicate on T", not explained away.
