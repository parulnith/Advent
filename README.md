# Going Big with TabPFN-4: Detecting Rare Cyberattacks Across 10 Million Network Logs

*Putting TabPFN-4's 10M-row context to work on real network intrusion logs — Advent of TabPFN-4 (Day 1 · Track 1: Apply it)*

Earlier this year, I wrote an [introductory post on TabPFN](https://medium.com/@pandeyparul/exploring-tabpfn-a-foundation-model-built-for-tabular-data-3ad3177cc17f) when TabPFN-2.5 had just pushed the context limit to around 100,000 rows. For a long time, the main hesitation with tabular foundation models was scale — real-world tables often run into millions of rows, so you still had to sample down or fall back to gradient-boosted trees.

With **TabPFN-4**, that ceiling jumps to **10 million rows in a single forward pass** (10× TabPFN-3.5 and 100× TabPFN-2.5). For Day 1 of the Advent of TabPFN-4 challenge, I wanted to test this scale on a practical problem where sampling down to 100,000 rows genuinely breaks down: detecting rare cyberattacks buried inside millions of network traffic logs.

You can follow along in the executed notebook in [`walkthrough.ipynb`](walkthrough.ipynb), inspect the data cleaning pipeline in [`preprocess.py`](preprocess.py), or rerun the entire benchmark in one command using [`run.py`](run.py).

## Table of Contents
- [Why this use case matters](#why-this-use-case-matters)
- [The dataset: CSE-CIC-IDS2018](#the-dataset-cse-cic-ids2018)
- [Data preprocessing & experimental setup](#data-preprocessing--experimental-setup)
- [Implementation](#implementation)
- [Results](#results)
- [Reproducing everything in one command](#reproducing-everything-in-one-command)
- [Conclusion](#conclusion)

---

## Why this use case matters

Before getting into the implementation, let's look at why seeing all the rows matters in network security.

Every day, organizations process millions of network connections, and the vast majority of them are completely normal traffic. Targeted, high-impact attacks — such as **SQL injection**, **cross-site scripting (XSS)**, or **web brute-force logins** — make up a tiny fraction of those logs, sometimes appearing only a handful of times per million flows. Missing even one of these intrusions can lead to a data breach, stolen credentials, or service downtime.

In practice, when a model can only ingest 100,000 rows, teams are forced to downsample their logs or rely on synthetic oversampling tricks like SMOTE. Downsampling looks harmless if you only glance at overall accuracy (~98.4% because almost everything is benign), yet in that 100k slice the rarest attack types almost completely disappear. Being able to pass 10 million real logs straight into TabPFN-4 lets the model see the actual rare attacks alongside full normal traffic — without throwing data away.

---

## The dataset: CSE-CIC-IDS2018

To test this in a realistic setting, I used the public **CSE-CIC-IDS2018** intrusion detection dataset published by the Canadian Institute for Cybersecurity:

- **Dataset overview:** [UNB CIC IDS-2018](https://www.unb.ca/cic/datasets/ids-2018.html)
- **Public download mirror (no login required):** [AWS Open Data Registry (`s3://cse-cic-ids2018`)](https://registry.opendata.aws/cse-cic-ids2018/)

Across all 10 days of processed CSV files (~6.9 GB total), there are **16.2 million network flows** spanning **15 classes** — normal `Benign` traffic plus 14 distinct attack types (DDoS, botnets, SSH/FTP brute force, infiltration, web brute force, XSS, and SQL injection).

To put the rarity into perspective, here is how many times the 5 rarest attacks show up when we take a realistic uniform slice of the logs at 100k, 500k, and 10M rows:

| Attack type | In 100k rows | In 500k rows | In 10M rows |
|---|---:|---:|---:|
| SQL Injection | 0 | 1 | 53 |
| Brute Force -XSS | 1 | 10 | 140 |
| Brute Force -Web | 2 | 18 | 364 |
| DDOS attack-LOIC-UDP | 6 | 52 | 1,069 |
| DoS attacks-Slowloris | 80 | 356 | 6,795 |

At 100k rows, SQL injection does not appear once, and XSS appears just once. At 10M rows, the model has 53 real SQL injection examples and 140 XSS examples to learn from.

---

## Data preprocessing & experimental setup

Because the raw CSVs total nearly 7 GB and contain a few known quirks, I wrote a standalone cleaning script in [`preprocess.py`](preprocess.py) backed by DuckDB so it runs smoothly on a standard 8 GB RAM machine without loading everything into pandas at once.

The script handles five straightforward steps:
1. Downloads all 10 official CSV files directly from public AWS Open Data.
2. Removes repeated header rows that appear mid-file in a few of the raw CSVs (`Label == 'Label'`).
3. Replaces text `"Infinity"` and `"NaN"` entries in packet/byte-rate columns with standard missing values.
4. Drops `Flow ID`, `Src IP`, `Src Port`, `Dst IP`, and `Timestamp` to avoid IP or time leakage, and removes 8 columns that are always zero across the dataset — leaving **70 numeric flow features**.
5. Creates a deterministic stratified 80/20 split (`seed=42`): a **10,000,000-row** shuffled training pool (`train_pool.parquet`) and a fixed **51,529-row** held-out test set (`test.parquet`, combining 40,000 random flows for realistic overall accuracy with up to 1,000 held-out flows per class so even the rarest attacks have solid test support).

From the shuffled training pool, I took nested prefixes of **100k**, **500k**, and **10M** rows (`100k ⊂ 500k ⊂ 10M`), preserving the true traffic ratios.

To keep the comparison clear and fair, every model was evaluated on the exact same held-out test set:
- **TabPFN-4 (`v4_default`)** via the Prior Labs hosted API at `100k`, `500k`, and `10M` rows, with default settings.
- **TabPFN-3.5 (`v3.5_default`)** via the Prior Labs hosted API at `100k` and `500k` rows, with default settings (TabPFN-3.5 caps at 1M rows and already took almost 9 minutes at 500k).
- **XGBoost (`hist`)** locally on a 2-core x86_64 CPU (Ubuntu 24.04, 8 GB RAM) at `100k` and `500k` rows. Because plain default XGBoost diverged on this 100,000:1 multiclass imbalance, I added `max_delta_step=1` and set `learning_rate=0.1`, `n_estimators=200`, and `max_depth=8` so it serves as a strong baseline.

---

## Implementation

### Installation

TabPFN-4 is available through the Prior Labs hosted API using `tabpfn-client`:

```bash
pip install -r requirements.txt
```

### Running TabPFN-4, TabPFN-3.5, and XGBoost

Just like earlier versions of TabPFN, the Python API follows a familiar scikit-learn style interface — pass `X_train` and `y_train` to `fit()`, then call `predict_proba()` on the held-out test set:

```python
import tabpfn_client
from xgboost import XGBClassifier

# TabPFN-4 (default settings via Prior Labs API)
clf_v4 = tabpfn_client.TabPFNClassifier(model_path="v4_default", random_state=42)
clf_v4.fit(X_train, y_train)
probas_v4 = clf_v4.predict_proba(X_test)

# TabPFN-3.5 comparison (default settings)
clf_v35 = tabpfn_client.TabPFNClassifier(model_path="v3.5_default", random_state=42)
clf_v35.fit(X_train, y_train)
probas_v35 = clf_v35.predict_proba(X_test)

# Local XGBoost baseline (max_delta_step=1 stabilizes extreme multiclass imbalance)
clf_xgb = XGBClassifier(
    objective="multi:softprob",
    n_estimators=200,
    max_depth=8,
    learning_rate=0.1,
    max_delta_step=1,
    subsample=0.8,
    colsample_bytree=0.8,
    tree_method="hist",
    n_jobs=-1,
    random_state=42,
)
clf_xgb.fit(X_train, y_train)
probas_xgb = clf_xgb.predict_proba(X_test)
```

For large 10M-row uploads, [`run.py`](run.py) uses `submit_predict()` and `save_model()` to checkpoint the server-side job safely while timing both upload/fit and GPU prediction. You can see the full data checks, tables, and plotting code executed step-by-step in [`walkthrough.ipynb`](walkthrough.ipynb).

---

## Results

### Rare web & injection attacks caught as data scales (`100k → 500k → 10M`)

This chart shows the clearest picture of what moving from 100k rows to 10M rows changes for the three rarest web and injection attacks:

![Rare attacks caught by TabPFN-4](results/plots/02_rare_attacks_by_scale.png)

At 100k rows, SQL injection is completely missed (`0%`), XSS is at `35%`, and Web brute force is at `20%`. At 10M rows — with default settings and no oversampling — TabPFN-4 catches **72% of SQL injections**, **100% of XSS**, and **80% of Web brute force** attacks.

### Scaling quality and speed (TabPFN-4 vs. TabPFN-3.5 vs. XGBoost)

![Scaling and Speed](results/plots/01_scaling_and_speed.png)

Comparing TabPFN-4 directly against TabPFN-3.5 makes the speed difference easy to see. At 500k rows, TabPFN-3.5 took **523.2 seconds** (almost 9 minutes), while TabPFN-4 finished the exact same data in **43.1 seconds** — roughly **12× faster** — while scoring 9 points higher on average rare-attack recall (`71.9%` vs. `62.8%`).

### Best-scale comparison across models

Notice in the chart below that overall **Accuracy** stays flat at `0.984` across all three models, while **Macro-F1** and **Avg Rare-Attack Recall** separate clearly once TabPFN-4 sees all 10 million rows:

![Best-scale model comparison](results/plots/03_model_comparison_best_scale.png)

### Summary table (accuracy, runtime, and hardware)

| Model | Train rows | Accuracy | Macro-F1 (15 classes) | Avg recall on 5 rarest attacks | Upload / fit | Predict | Total time | Hardware |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| XGBoost (tuned) | 100,000 | 98.36% | 0.6870 | 36.3% | 38.6s | 1.1s | 39.7s | Local CPU (2 cores, x86_64) |
| TabPFN-3.5 (default) | 100,000 | 98.39% | 0.7035 | 41.0% | 1.7s | 52.6s | 54.3s | Prior Labs API (`v3.5_default`) |
| TabPFN-4 (default) | 100,000 | 98.38% | 0.7412 | 50.6% | 3.9s | 11.7s | 15.5s | Prior Labs API (`v4_default`) |
| XGBoost (tuned) | 500,000 | 98.42% | 0.7615 | 52.5% | 212.3s | 1.3s | 213.7s | Local CPU (2 cores, x86_64) |
| TabPFN-3.5 (default) | 500,000 | 98.40% | 0.7895 | 62.8% | 7.2s | 516.0s | 523.2s | Prior Labs API (`v3.5_default`) |
| TabPFN-4 (default) | 500,000 | 98.42% | 0.8037 | 71.9% | 10.0s | 33.1s | 43.1s | Prior Labs API (`v4_default`) |
| **TabPFN-4 (default)** | **10,000,000** | **98.42%** | **0.8592** | **83.6%** | **99.9s** | **1,482.2s** | **26.4 min** | Prior Labs API (`v4_default`) |

*How timings were measured:* For TabPFN, `Upload / fit` was timed with wall-clock `time.perf_counter()` (including Parquet upload) and `Predict` uses the server-reported GPU time from `last_predict_timings['predict_s']`. For XGBoost, both fit and predict were timed with `time.perf_counter()` on the local 2-core CPU (8 GB RAM). Full raw outputs live in [`results/summary.csv`](results/summary.csv) and [`results/benchmark_results.json`](results/benchmark_results.json).

### Breakdown across the 5 rarest attacks

| Model | Train rows | SQL Injection | Brute Force -XSS | Brute Force -Web | DDOS attack-LOIC-UDP | DoS attacks-Slowloris |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost (tuned) | 100k | 0.0% (`n=0`) | 0.0% (`n=1`) | 0.0% (`n=2`) | 84.4% (`n=6`) | 96.9% (`n=80`) |
| TabPFN-3.5 | 100k | 0.0% (`n=0`) | 0.0% (`n=1`) | 19.5% (`n=2`) | 87.6% (`n=6`) | 97.9% (`n=80`) |
| TabPFN-4 | 100k | 0.0% (`n=0`) | 34.8% (`n=1`) | 19.5% (`n=2`) | 98.8% (`n=6`) | 100.0% (`n=80`) |
| XGBoost (tuned) | 500k | 0.0% (`n=1`) | 60.9% (`n=10`) | 18.7% (`n=18`) | 83.2% (`n=52`) | 99.6% (`n=356`) |
| TabPFN-3.5 | 500k | 0.0% (`n=1`) | 71.7% (`n=10`) | 46.3% (`n=18`) | 96.0% (`n=52`) | 100.0% (`n=356`) |
| TabPFN-4 | 500k | 0.0% (`n=1`) | 95.7% (`n=10`) | 68.3% (`n=18`) | 95.7% (`n=52`) | 100.0% (`n=356`) |
| **TabPFN-4** | **10M** | **72.2%** (`n=53`) | **100.0%** (`n=140`) | **80.5%** (`n=364`) | 65.0% (`n=1,069`) | **100.0%** (`n=6,795`) |

---

## Reproducing everything in one command

Everything downloads directly from public AWS Open Data (no Kaggle keys or logins required) and runs from one command:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export PRIORLABS_API_KEY="your_prior_labs_api_key"
python run.py
```

If you want to inspect the estimated API token cost before spending any credits, run:

```bash
python run.py --estimate-cost
```

---

## Conclusion

Seeing TabPFN go from 1,000 rows in the original paper to 100,000 rows in TabPFN-2.5 and now **10 million rows in TabPFN-4** changes which real-world problems you can hand directly to a tabular foundation model. On network intrusion logs, where overall accuracy hides complete blindness to rare attacks, passing all 10 million rows in one forward pass lifted rare-attack recall from `50.6%` to `83.6%` and took SQL injection from `0%` to `72.2%` without tuning or synthetic oversampling — while running roughly 12× faster than TabPFN-3.5 at 500k rows.

There is still plenty more to explore here, such as passing `sample_weight` to further balance rare attack classes like `DDOS attack-LOIC-UDP` or using TabPFN-4's KV cache (`fit_mode="fit_with_cache"`) for repeated batch scoring. For more on TabPFN-4's capabilities, the official [Prior Labs documentation](https://docs.priorlabs.ai) is a great place to dive deeper.
