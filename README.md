# Finding Rare Cyberattacks in 10 Million Network Logs with TabPFN-4

This is my entry for **Advent of TabPFN-4 (Day 1 — Track 1: Apply it)**.

- **Notebook walkthrough (code, data checks, and charts):** [`walkthrough.ipynb`](walkthrough.ipynb)
- **Data download & cleaning script:** [`preprocess.py`](preprocess.py)
- **One-command benchmark runner:** [`run.py`](run.py)

## Why this use case matters

Every day, companies handle millions of normal network connections across their servers. Serious, targeted attacks — like **SQL injection**, **cross-site scripting (XSS)**, or **web brute-force logins** — make up a tiny fraction of that traffic, sometimes only a few events out of a million rows.

Missing even one of those rare intrusions can mean a data breach, leaked customer records, or service downtime. The problem is that when ML models can only handle small samples (like 100,000 rows), teams have to downsample their logs. Once you downsample, the rarest attacks almost disappear from the training data. Overall accuracy still looks great (~98.4%) because almost all traffic is benign, so a security team can easily miss that their model is catching **0% of SQL injections**.

Because **TabPFN-4** accepts up to **10 million rows in one pass**, we can pass millions of real network logs directly into the model without downsampling or inventing synthetic rows.

## The dataset

I used the public **CSE-CIC-IDS2018** intrusion detection dataset from the Canadian Institute for Cybersecurity:

- **Dataset page:** [UNB CIC IDS-2018](https://www.unb.ca/cic/datasets/ids-2018.html)
- **Public download mirror (no login required):** [AWS Open Data Registry (`s3://cse-cic-ids2018`)](https://registry.opendata.aws/cse-cic-ids2018/)

Across all 10 days of CSV logs, there are **16.2 million network flows** labeled into **15 classes** (normal `Benign` traffic plus 14 attack types). Here is how often the 5 rarest attacks appear in a realistic random slice of the logs:

| Attack type | In 100k rows | In 500k rows | In 10M rows |
|---|---:|---:|---:|
| SQL Injection | 0 | 1 | 53 |
| Brute Force -XSS | 1 | 10 | 140 |
| Brute Force -Web | 2 | 18 | 364 |
| DDOS attack-LOIC-UDP | 6 | 52 | 1,069 |
| DoS attacks-Slowloris | 80 | 356 | 6,795 |

## Data preprocessing and setup

The full preprocessing logic is in [`preprocess.py`](preprocess.py) (which calls [`src/data.py`](src/data.py)) and runs through DuckDB so it stays within normal laptop memory:

1. Downloads all 10 official CSV files (~6.9 GB) from public AWS Open Data.
2. Strips repeated header lines that appear mid-file in a few of the raw CSVs.
3. Converts text `"Infinity"` and `"NaN"` values in byte/packet-rate columns into standard missing values.
4. Drops `Flow ID`, `Src IP`, `Src Port`, `Dst IP`, and `Timestamp` so models cannot memorize IPs or timestamps, and removes 8 columns that are always zero (leaving **70 numeric flow features**).
5. Splits the data 80/20 stratified by class (`seed=42`) into a **10,000,000-row** shuffled training pool and a fixed **51,529-row** test set (40,000 random flows for realistic accuracy, plus up to 1,000 held-out flows per class so every rare attack has real test examples).

Using the exact same held-out test set, I ran:

- **TabPFN-4** (`v4_default`, hosted API) on `100k`, `500k`, and `10M` rows — default settings.
- **TabPFN-3.5** (`v3.5_default`, hosted API) on `100k` and `500k` rows — default settings (caps at 1M rows and already took almost 9 minutes at 500k).
- **XGBoost** (`hist`, local 2-core CPU) on `100k` and `500k` rows. Plain default XGBoost and LightGBM struggled on this 100,000:1 class imbalance, so I added `max_delta_step=1` and set `learning_rate=0.1`, `n_estimators=200`, `max_depth=8` for a solid baseline.

## Results

### Rare web & injection attacks caught as data scales (`100k → 500k → 10M`)

![Rare attacks caught by TabPFN-4](results/plots/02_rare_attacks_by_scale.png)

### Scaling quality and speed (TabPFN-4 vs. TabPFN-3.5 vs. XGBoost)

![Scaling and Speed](results/plots/01_scaling_and_speed.png)

### Best-scale comparison across models

Notice that overall **Accuracy** stays at `0.984` for all three models, while **Avg Rare-Attack Recall** climbs from `0.525` (XGBoost) to `0.628` (TabPFN-3.5) to `0.835` (TabPFN-4 at 10M rows):

![Best-scale model comparison](results/plots/03_model_comparison_best_scale.png)

### Full numbers (accuracy, runtime, and hardware)

| Model | Train rows | Accuracy | Macro-F1 (15 classes) | Avg recall on 5 rarest attacks | Upload / fit | Predict | Total time | Hardware |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| XGBoost (tuned) | 100,000 | 98.36% | 0.6870 | 36.3% | 38.6s | 1.1s | 39.7s | Local CPU (2 cores, x86_64) |
| TabPFN-3.5 (default) | 100,000 | 98.39% | 0.7035 | 41.0% | 1.7s | 52.6s | 54.3s | Prior Labs API (`v3.5_default`) |
| TabPFN-4 (default) | 100,000 | 98.38% | 0.7412 | 50.6% | 3.9s | 11.7s | 15.5s | Prior Labs API (`v4_default`) |
| XGBoost (tuned) | 500,000 | 98.42% | 0.7615 | 52.5% | 212.3s | 1.3s | 213.7s | Local CPU (2 cores, x86_64) |
| TabPFN-3.5 (default) | 500,000 | 98.40% | 0.7895 | 62.8% | 7.2s | 516.0s | 523.2s | Prior Labs API (`v3.5_default`) |
| TabPFN-4 (default) | 500,000 | 98.42% | 0.8037 | 71.9% | 10.0s | 33.1s | 43.1s | Prior Labs API (`v4_default`) |
| **TabPFN-4 (default)** | **10,000,000** | **98.42%** | **0.8592** | **83.6%** | **99.9s** | **1,482.2s** | **26.4 min** | Prior Labs API (`v4_default`) |

*(How timings were measured: for TabPFN, `Upload / fit` is wall-clock `time.perf_counter()` including Parquet upload, and `Predict` is the server GPU time from `last_predict_timings['predict_s']`. For XGBoost, fit and predict were timed with `time.perf_counter()` on the same Ubuntu 24.04 machine with 2 x86_64 CPU cores and 8 GB RAM. Raw logs are saved in `results/benchmark_results.json` and `results/summary.csv`.)*

### Breakdown on the 5 rarest attacks

| Model | Train rows | SQL Injection | Brute Force -XSS | Brute Force -Web | DDOS attack-LOIC-UDP | DoS attacks-Slowloris |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost (tuned) | 100k | 0.0% (`n=0`) | 0.0% (`n=1`) | 0.0% (`n=2`) | 84.4% (`n=6`) | 96.9% (`n=80`) |
| TabPFN-3.5 | 100k | 0.0% (`n=0`) | 0.0% (`n=1`) | 19.5% (`n=2`) | 87.6% (`n=6`) | 97.9% (`n=80`) |
| TabPFN-4 | 100k | 0.0% (`n=0`) | 34.8% (`n=1`) | 19.5% (`n=2`) | 98.8% (`n=6`) | 100.0% (`n=80`) |
| XGBoost (tuned) | 500k | 0.0% (`n=1`) | 60.9% (`n=10`) | 18.7% (`n=18`) | 83.2% (`n=52`) | 99.6% (`n=356`) |
| TabPFN-3.5 | 500k | 0.0% (`n=1`) | 71.7% (`n=10`) | 46.3% (`n=18`) | 96.0% (`n=52`) | 100.0% (`n=356`) |
| TabPFN-4 | 500k | 0.0% (`n=1`) | 95.7% (`n=10`) | 68.3% (`n=18`) | 95.7% (`n=52`) | 100.0% (`n=356`) |
| **TabPFN-4** | **10M** | **72.2%** (`n=53`) | **100.0%** (`n=140`) | **80.5%** (`n=364`) | 65.0% (`n=1,069`) | **100.0%** (`n=6,795`) |

## A few honest notes & limitations

- At `500k` rows, TabPFN-4 was **12× faster than TabPFN-3.5** (`43.1s` vs `523.2s`) with higher rare-attack recall, and at `10M` rows it caught **72.2% of SQL injections** and **100% of XSS** without tuning.
- `Infilteration` stayed low (`3.6%` recall even with `100,026` training rows) across every model because those attacks happen mostly on the host machine and look almost identical to normal traffic in network-flow logs.
- `DDOS attack-LOIC-UDP` recall dropped from `95.7%` at `500k` to `65.0%` at `10M` (precision stayed `100%`), likely because the benign class grows to 8.3M rows; using `sample_weight` in TabPFN-4 would be a logical next step.
- Running `10M × 70` took ~26.4 minutes total, which fits a batch or nightly job well; for instant repeated scoring on smaller slices, local XGBoost (~1.3s predict) or TabPFN KV caching is faster.

## How to rerun everything in one command

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export PRIORLABS_API_KEY="your_prior_labs_api_key"
python run.py reproduce
```

Or run preprocessing on its own first and inspect API token costs before spending any credits:

```bash
python preprocess.py
python run.py estimate-cost --scales 100000,500000,10000000
```
