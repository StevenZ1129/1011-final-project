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

## 数据切分

P（候选训练池）2012-2016 · R（reference）2017，分 Q1-Q4 四个季度 · D（开发集）2018 · T（锁定测试集）2019。每个切分块的最后一个交易日都删掉了，因为它的 target 会跨到下一块。

T 只评估了一次，而且是在写好 `outputs/interventions/PREREGISTRATION.md` 之后才跑的。这份文件的 SHA-256 记录在 `outputs/interventions/final_test/config.json` 里。

## 审计发现的数据问题

- FNSPID 超过 99.5% 的新闻时间戳只有日期没有时刻，所以日期为 *d* 的新闻从 *d* 之后的第一个交易日才开始使用。
- 两个新闻文件有约 54.9 万条 URL 重复；约 14% 的行是一条标题挂在多只股票上的"列表类"新闻。
- 价格文件是由不同时期下载的数据拼接起来的，有假的拆股级跳变（例如 2020-07-06）。2010-2019 年除了少数几行（已删除）之外是干净的。
- 2016 年底的 505 只成分股里有 73 只在 FNSPID 里没有价格文件（幸存者偏差）。
