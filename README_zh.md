# 时间迁移下基于 Reference 的训练数据选择

Fundamentals of NLP 课程期末项目。实验场景：用 FNSPID 金融新闻和日度股价，预测 2016 年底标普 500 成分股的次日（市场调整）收益。

[English README](README.md)

## 数据（不在仓库里）

| 内容 | 来源 | 用到它的脚本 |
|---|---|---|
| FNSPID 新闻和价格（约 29 GB） | <https://huggingface.co/datasets/Zihan1004/FNSPID>，放到 `data/raw/`（`All_external.csv`、`nasdaq_exteral_data.csv`、`full_history.zip`） | 全部 |
| Loughran-McDonald 金融词典 1993-2025（CSV） | <https://sraf.nd.edu/loughranmcdonald-master-dictionary/>，放到 `data/ref/LM_MasterDictionary_1993-2025.csv` | `score_headlines.py` |
| 标普 500 成分股名单（Wikipedia 2016-12-30 的历史版本和当前版本） | 已在 `data/ref/` 里 | `make_universe.py` |

环境：Python 3.13，需要 pandas、numpy、scikit-learn、scipy、pyarrow、matplotlib、torch；FinBERT 还需要 `transformers`。需要 torch/transformers 的脚本是用 `.venv/bin/python` 跑的。这个 venv 用 `--system-site-packages` 创建，再 `pip install transformers`。读取下载数据的脚本建议用 `python -I` 运行。

## 流程

| 步骤 | 脚本 | 输出 |
|---|---|---|
| 0. 数据审计 | `src/fnspid_audit.py` | `outputs/audit/` |
| 1. 股票池和行业分类 | `src/make_universe.py` | `data/ref/securities_2016.csv` |
| 2. 在 FNSPID 上复现之前的经典 ML 项目 | `src/reproduce_ml_project.py`（特征在 `src/price_features.py`） | `outputs/reproduction/` |
| 3. 清洗新闻标题（去重、标记列表类标题） | `src/build_news_table.py` | `data/interim/news_headlines.parquet` |
| 4. LM 词典和 FinBERT 打分 | `src/score_headlines.py` | `data/interim/headline_scores.parquet` |
| 5. stock-day 新闻特征（滞后一天的规则） | `src/news_features.py` | `data/interim/news_features_{lag,same}.parquet` |
| 6. 文本特征到底有没有用 | `src/news_ablation.py`、`src/news_diagnostics.py` | `outputs/news_ablation/` |
| 7. 构建 P/R/D/T 面板 | `src/build_panel.py` | `data/interim/panel.parquet` |
| 8. GLISTER vs 随机选择、reference 窗口敏感性 | `src/run_selection.py`、`src/analyze_selection.py` | `outputs/selection/dev/` |
| 9. coverage intervention（开发集） | `src/run_interventions.py`、`src/analyze_interventions.py` | `outputs/interventions/dev/` |
| 10. 锁定测试集、预注册的比较 | `src/run_interventions.py --final-test`、`src/evaluate_preregistered.py` | `outputs/interventions/final_test/` |
| 11. Span-transfer 季度审计 | `src/audit_pool_quarters.py` | `outputs/span_transfer/pool_quarter_audit.csv` |
| 12. Span-transfer 训练（开发集） | `src/run_span_transfer.py` | `outputs/span_transfer/dev/` |
| 13. Span-transfer 结果分析 | `src/analyze_span_transfer.py` | `outputs/span_transfer/dev/analysis/` |
| 14. MLP 学习曲线诊断（开发集） | `src/diagnose_mlp_learning_curves.py` | `outputs/mlp_training_diagnostic/` |
| 15. 同子集 Ridge 对照（开发集） | `src/run_ridge_subset_diagnostic.py` | `outputs/ridge_subset_diagnostic/` |

## 数据切分

P（候选训练池）2012-2016 · R（reference）2017，分 Q1-Q4 四个季度 · D（开发集）2018 · T（锁定测试集）2019。每个切分块的最后一个交易日都删掉了，因为它的 target 会跨到下一块。

T 只评估了一次，而且是在写好 `outputs/interventions/PREREGISTRATION.md` 之后才跑的。这份文件的 SHA-256 记录在 `outputs/interventions/final_test/config.json` 里。

## 审计发现的数据问题

- FNSPID 超过 99.5% 的新闻时间戳只有日期没有时刻，所以日期为 *d* 的新闻从 *d* 之后的第一个交易日才开始使用。
- 两个新闻文件有约 54.9 万条 URL 重复；约 14% 的行是一条标题挂在多只股票上的"列表类"新闻。
- 价格文件是由不同时期下载的数据拼接起来的，有假的拆股级跳变（例如 2020-07-06）。2010-2019 年除了少数几行（已删除）之外是干净的。
- 2016 年底的 505 只成分股里有 73 只在 FNSPID 里没有价格文件（幸存者偏差）。

## Span-transfer：已完成训练和初步分析

比较不同时期的 P 数据迁移到 D（2018）的表现。P 共 509,957 条，按特征日期分成 2012Q1–2016Q4 的 20 个季度。每季度无放回抽 20,000 条，再加一个从全 P 无放回随机抽 20,000 条的对照；种子 0–4，共 105 次训练，已全部完成。每次的子集固定，20,000 条约为全 P 的 3.92%。

直接沿用 B（`src/run_selection.py`）的 MLP 和训练/评估函数：35→64→32→1，Adam，学习率 0.001，weight decay 1e-5，3,000 次更新，batch size 512；每次重新初始化权重和优化器。同一种子用于配对抽样和初始化。训练 batch 按 B 原函数有放回抽取，标准化在全 P 上拟合。不使用 R 梯度、不重选子集，只评估 D，未使用 T。保留 panel 的清除规则，未额外删除内部季度末跨季度的标签。

在仓库根目录运行：

```bash
python3 -I src/audit_pool_quarters.py
python3 -I src/run_span_transfer.py
python3 -I src/analyze_span_transfer.py
```

| 训练数据 | D-MSE（5 个种子均值 ± SD） | 相对全 P 随机的 MSE 差值 | 配对获胜 |
|---|---|---|---|
| 全 P 随机 | 2.8773 ± 0.0354 | — | — |
| 2015Q3 | 2.8417 ± 0.0221 | −0.0356 | 5/5 |
| 2016Q4（最近） | 3.0734 ± 0.0850 | +0.1961 | 0/5 |

20 个季度中有 19 个平均 MSE 高于全 P 随机；2015Q3 低约 1.24%，但 MAE 高约 0.002556。按对照绝对误差分桶，其最高误差 10% 样本的改善抵消了小误差样本的恶化；月度表现有 6 个月改善、6 个月变差。零预测 MSE 为 2.4906，优于这些 MLP。结果不支持简单的“越近越好”，也不能宣称模型已具有预测优势或全面的时间稳健性。

四张图和结果表位于 `outputs/span_transfer/dev/analysis/`：

| 图 | 内容 |
|---|---|
| `fig_quarter_performance.png` | 季度 MSE、种子间差异及全 P/零预测对照 |
| `fig_quarter_characteristics.png` | 季度特性与表现的探索性关系 |
| `fig_focus_errors_and_months.png` | 2015Q3 的误差分位数和月度差异 |
| `fig_error_contributions.png` | 对照误差分桶对 MSE/MAE 差值的贡献 |

季度审计在 `outputs/span_transfer/pool_quarter_audit.csv`；训练汇总和配对比较在 `outputs/span_transfer/dev/summary_by_cohort.csv`、`paired_vs_all_P_random.csv`。分析目录包含 `quarter_characteristics_and_performance.csv`、`descriptive_correlations.csv`、月度差异和误差贡献表。

季度相关分析和事后选出的 2015Q3 案例属于开发集探索，不能据此确认迁移机制；种子间 SD 不是时间泛化的置信区间。原计划与 2017 参考期的分布距离分类器 AUC、分布匹配选样尚未实现。此实验的 20,000 条预算也不等于 B 的 5%/10%/20%，不能直接作为预算匹配的比较。

## 学习器诊断：MLP 学习曲线与同子集 Ridge 对照已完成

两轮诊断均沿用已保存的 5 个全 P 随机子集，每个 20,000 条，保持 B 的特征、行业编码和只在 P 上拟合的标准化，仅评估 D（2018），未评估 R/T。

MLP 运行 2 种 weight decay（1e-5、1e-3）× 5 个种子，共 10 次训练，在第 0、100、300、500、1,000、2,000、3,000 步记录指标和检查点。原配置第 3,000 步的预测在 5 个种子上均与旧结果完全一致。原配置平均训练 MSE 从第 100 步的 1.976197 降至第 3,000 步的 1.586262，平均 D-MSE 却从 2.499177 升至 2.877336，显示过拟合迹象。较强正则化在 5 个配对种子上都改善最终 D-MSE，但其平均值 2.821172 仍未优于零预测。第 0 步是未训练的随机 MLP，不是零预测。

Ridge 使用相同子集和输入，保留截距，固定 alpha 为 1、100、10000，共 15 次确定性拟合；直接读取 MLP 第 100、3,000 步的保存预测作为对照，没有重新训练 MLP。Ridge 的 alpha 与 Adam 的 weight decay 不可按数值直接比较。

| 配置 | D-MSE 均值 | D-MSE SD | 平均每日 IC |
|---|---:|---:|---:|
| 零预测 | 2.490559 | — | — |
| Ridge，alpha=10000 | 2.493981 | 0.001269 | -0.008401 |
| MLP，100 步（weight decay 1e-5） | 2.499177 | 0.004649 | -0.004044 |
| Ridge，alpha=100 | 2.499851 | 0.002451 | -0.007109 |
| Ridge，alpha=1 | 2.500649 | 0.002389 | -0.006842 |
| MLP，3,000 步（weight decay 1e-5） | 2.877336 | 0.035423 | 0.001131 |

每个模型先在整个 D 上对 stock-day 等权计算 MSE，再对 5 个结果求平均；SD 是种子/子集间标准差，不是时间泛化的置信区间。Ridge 的种子只标识不同训练子集；零预测只有一套结果，SD 和 IC 不适用。

限制拟合能缓解误差，但已检查配置的平均 D-MSE 均未优于零预测；alpha=10000 的 Ridge 在 5 个子集上也都未优于零预测。原 span-transfer 的 105 次结果保留，其季度差异应限定为当前学习器和训练配置下的开发集相对表现，不能直接归因于季度的普遍可迁移价值。尚未全面替换学习器或重跑各季度；R 的分布距离 AUC 和分布匹配选样仍未实现。所有新发现均为 D 上的探索，未进行新的封存测试确认。

完整设置、结果与限制见[学习器诊断记录](reports/learner_diagnostic_summary.md)。已完成的输出：

| 诊断 | 结果表 | 图 |
|---|---|---|
| MLP（10 次训练） | [学习曲线汇总](outputs/mlp_training_diagnostic/dev_20261209T164743_619512Z/learning_curve_summary.csv) | [学习曲线](outputs/mlp_training_diagnostic/dev_20261209T164743_619512Z/fig_learning_curves.png)、[训练/开发误差差距](outputs/mlp_training_diagnostic/dev_20261209T164743_619512Z/fig_generalization_gap.png) |
| Ridge（15 次拟合） | [汇总](outputs/ridge_subset_diagnostic/dev_20261210T161751_369719Z/summary.csv)、[配对差值](outputs/ridge_subset_diagnostic/dev_20261210T161751_369719Z/paired_MSE_differences.csv) | [模型对照图](outputs/ridge_subset_diagnostic/dev_20261210T161751_369719Z/fig_ridge_vs_mlp.png) |
