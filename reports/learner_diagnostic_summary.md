# Learner Diagnostic Record: MLP Learning Curves and Same-Subset Ridge Comparison

Record date: 2026-12-10. Scope: exploratory development-set diagnostics; R/T were not evaluated. This record does not replace the original experimental results.

## 1. Diagnostic Questions and Shared Setup

In the original span-transfer experiment, the MLP trained on 20,000 rows sampled uniformly from all P had a mean MSE of 2.877336 on the 2018 development set, exceeding the zero-prediction MSE of 2.490559. These diagnostics examine whether longer training worsens development performance and whether more constrained learners reduce the error.

- Candidate training pool P: 2012–2016, with 509,957 stock-day observations.
- Diagnostic training data: reuse the five all-P random subsets saved by the original span-transfer experiment, with 20,000 rows sampled without replacement for each seed. Here, "all-P random" means sampling a subset from the entire pool, not training on all P. The sample budget is approximately 3.92% of P.
- Development set D: 2018, with 105,392 stock-day observations. Both diagnostic rounds use the same D and row ordering.
- Features and preprocessing: retain B's 24 numerical/news features and 11 sector indicators, giving 35 input dimensions. Numerical standardization uses means and standard deviations from all P only.
- Target: the simple return from the close on day t to the next trading day's close, minus the corresponding stock pool's equal-weighted mean return, multiplied by 100 and expressed in percentage points. The market proxy is the pool's equal-weighted mean, not an external market index. Inputs include closing information for day t, so this is an after-close forecasting setup.
- Zero prediction: predict a market-adjusted return of 0 for every D observation. This requires no training and has no seed variation; it does not mean predicting a stock price of 0.
- Evaluation: MSE, MAE, mean daily cross-sectional Spearman IC, and prediction means and standard deviations. The 2019 test set T was not used to choose configurations.

For the result tables, each fitted model's MSE first weights every stock-day in D equally; these five model-level MSEs are then averaged. The five prediction vectors are not averaged before calculating MSE. Reported MSE SD is the sample standard deviation across the five MSEs, not a confidence interval for temporal generalization. MLP seeds jointly affect subset sampling, initialization and batch ordering. Ridge uses a deterministic solver, so its seeds only identify different saved subsets.

## 2. Round One: MLP Learning Curves

Setup: directly reuse B's 35→64→32→1 MLP with Adam, learning rate 0.001 and batch size 512. Weight decay is either 1e-5 or 1e-3, with seeds 0–4 for each configuration, giving 10 completed fits. Each fit runs for up to 3,000 updates. Metrics on the complete selected training subset and D, predictions, and model checkpoints are saved at updates 0, 100, 300, 500, 1,000, 2,000 and 3,000. No automatic early stopping is performed.

At update 3,000, the original configuration's maximum absolute prediction difference from the saved span-transfer predictions is 0 for all five seeds, confirming exact reproduction of the original training. Update 0 is a randomly initialized, untrained MLP, not the zero-prediction baseline.

All values below are means across the five seeds:

| Updates | Original training MSE | Original D-MSE | Stronger-regularization D-MSE |
|---:|---:|---:|---:|
| 0 | 2.006010 | 2.511549 | 2.511549 |
| 100 | 1.976197 | 2.499177 | 2.498618 |
| 300 | 1.956982 | 2.512565 | 2.510938 |
| 500 | 1.931687 | 2.529114 | 2.523700 |
| 1,000 | 1.854217 | 2.594678 | 2.577289 |
| 2,000 | 1.704714 | 2.750199 | 2.711098 |
| 3,000 | 1.586262 | 2.877336 | 2.821172 |

Observations and interpretation:

- Original training MSE continues to decrease, while mean D-MSE increases at each inspected checkpoint after update 100. This provides clear signs of overfitting and poor transfer of later fitting. P and D already have different distributions, so a training error below development error alone does not establish overfitting; the key evidence is the divergence of the curves as training continues.
- Under the original configuration, the mean single-model prediction SD on D increases from 0.079358 at update 100 to 0.620535 at update 3,000, alongside worsening development error.
- At update 3,000, stronger regularization lowers D-MSE for all five paired seeds. However, its mean D-MSE remains 2.821172 and does not beat zero prediction.
- Among the limited checkpoints inspected, both configurations attain their lowest five-seed mean D-MSE at update 100. This does not mean every seed has its best checkpoint at 100, nor establish that the exact optimal number of updates is 100. Mean performance at update 100 still does not beat zero prediction.

## 3. Round Two: Same-Subset Ridge Comparison

Setup: retain the same subsets, input matrix and D. Fit Ridge with an intercept and fixed alpha values of 1, 100 and 10000, giving 15 completed deterministic fits. Use the Cholesky solver with B's preprocessed inputs converted to float64. The MLP is not retrained; comparisons directly read its saved predictions at updates 100 and 3,000 under the original weight decay=1e-5.

Ridge minimizes the sum of squared errors plus alpha times the squared coefficient norm. Alpha is not numerically comparable with Adam weight decay. This round does not automatically select a configuration as the final model.

| Model/configuration | Mean D-MSE | D-MSE SD | Mean D-MAE | Mean daily IC | Mean single-model prediction SD |
|---|---:|---:|---:|---:|---:|
| Zero prediction | 2.490559 | N/A | 1.033198 | N/A | 0.000000 |
| Ridge, alpha=10000 | 2.493981 | 0.001269 | 1.034197 | −0.008401 | 0.047020 |
| MLP, update 100 | 2.499177 | 0.004649 | 1.035598 | −0.004044 | 0.079358 |
| Ridge, alpha=100 | 2.499851 | 0.002451 | 1.035976 | −0.007109 | 0.086131 |
| Ridge, alpha=1 | 2.500649 | 0.002389 | 1.036232 | −0.006842 | 0.090517 |
| MLP, update 3,000 | 2.877336 | 0.035423 | 1.130190 | 0.001131 | 0.620535 |

Observations and interpretation:

- With identical training subsets and features, Ridge has lower D-MSE than the MLP at update 3,000, supporting the interpretation that constraining fitting can reduce error.
- As alpha increases, Ridge predictions fluctuate less and MSE approaches zero prediction. Alpha=10000 has the lowest mean MSE among the Ridge configurations inspected, but its mean MSE remains approximately 0.14% above zero prediction. It does not beat zero prediction on any of the five subsets, and its MAE is also slightly worse.
- Ridge's mean IC is slightly negative, while the MLP's IC is close to zero. These results do not provide evidence of a positive ranking advantage; no claim of statistical significance is made here.
- Moving closer to zero prediction demonstrates reduced excess loss in the current evaluation, but does not by itself establish a stronger predictive signal.

## 4. Current Conclusions and Limitations

On the same all-P random subsets, longer MLP training decreases training error while increasing development error. Shorter training or stronger learner constraints can substantially reduce error, but none of the configurations inspected beats zero prediction in mean D-MSE.

This conclusion concerns the current features, target, subset budget, candidate configurations and 2018 development period. It does not establish that all models, features or future periods are unpredictable, nor separately identify the causal contributions of temporal distribution change and finite-sample fitting.

Retain the original 105 span-transfer fits. Quarter differences should be interpreted as "relative performance in 2018 under a fixed learner and training configuration," not direct evidence that 2015Q3 data have universally better transferable predictive value. These diagnostics examine only the all-P random control; whether quarter rankings change under a modified training configuration has not been measured.

All configuration comparisons and checkpoint observations use D and remain development-set exploration, not new independent test confirmation. No wholesale learner replacement or full quarter rerun is being performed at this stage. Whether to add a comparison under a uniformly revised learner configuration remains a team decision. If pursued, all compared selection methods should use consistent configurations and matched budgets. Changing from 3,000 to 100 updates changes the computational budget and must not be presented as a comparison with unchanged training cost.

## 5. Files and Supporting Evidence

### Original Span-Transfer Experiment

- [Run configuration](../outputs/span_transfer/dev/config.json)
- [Five-seed summary](../outputs/span_transfer/dev/summary_by_cohort.csv)
- Saved subsets and predictions: `outputs/span_transfer/dev/individual_runs/all_P_random_seed{0..4}.npz`.

### MLP Learning Curves: Completed 2026-12-09

Directory: `outputs/mlp_training_diagnostic/dev_20261209T164743_619512Z/`

- [Run configuration](../outputs/mlp_training_diagnostic/dev_20261209T164743_619512Z/config.json)
- [Learning-curve summary](../outputs/mlp_training_diagnostic/dev_20261209T164743_619512Z/learning_curve_summary.csv)
- [Learning-curve figure](../outputs/mlp_training_diagnostic/dev_20261209T164743_619512Z/fig_learning_curves.png)
- [Training/development error-gap figure](../outputs/mlp_training_diagnostic/dev_20261209T164743_619512Z/fig_generalization_gap.png)
- Per-seed reproduction checks: `wd_1e-05_seed{0..4}/original_run_comparison.json` within this directory.
- [Diagnostic script](../src/diagnose_mlp_learning_curves.py)

### Same-Subset Ridge Comparison: Completed 2026-12-10

Directory: `outputs/ridge_subset_diagnostic/dev_20261210T161751_369719Z/`

- [Run configuration](../outputs/ridge_subset_diagnostic/dev_20261210T161751_369719Z/config.json)
- [Result summary](../outputs/ridge_subset_diagnostic/dev_20261210T161751_369719Z/summary.csv)
- [Paired MSE differences](../outputs/ridge_subset_diagnostic/dev_20261210T161751_369719Z/paired_MSE_differences.csv)
- [Model-comparison figure](../outputs/ridge_subset_diagnostic/dev_20261210T161751_369719Z/fig_ridge_vs_mlp.png)
- [Diagnostic script](../src/run_ridge_subset_diagnostic.py)

Both diagnostic directories contain development-row mappings and training-subset indices. The MLP directory additionally stores checkpoint predictions and model states; the Ridge directory stores predictions and coefficients for each configuration. Use the original CSV files for full precision; tables in this record retain 6 decimal places.

This file is an internal experimental diagnostic record for team discussion, verification and subsequent documentation, not final-report prose.
