# Going Big with TabPFN-4: Detecting Rare Cyberattacks in 10M Network Logs

*Advent of TabPFN-4 · Day 1 (Track 1: Apply it)*

Earlier this year, I [wrote about TabPFN-2.5](https://medium.com/@pandeyparul/exploring-tabpfn-a-foundation-model-built-for-tabular-data-3ad3177cc17f) when the context limit was around 100,000 rows. With **TabPFN-4** now accepting **10 million rows in a single forward pass**, I wanted to test it on a problem where sampling down to 100k rows actually breaks down: catching rare cyberattacks in network traffic logs.

- Full walkthrough & charts: [`walkthrough.ipynb`](walkthrough.ipynb)
- Data download & cleaning script: [`preprocess.py`](preprocess.py)
- One-command runner: [`run.py`](run.py)

## Why this use case matters

In real network logs, almost every connection is benign, while targeted attacks like **SQL injection**, **XSS**, and **web brute-force logins** appear only a few times per million rows. Missing even one can lead to a breach or downtime. When you downsample to 100k rows to fit smaller models, overall accuracy still sits around ~98.4%, hiding the fact that the rarest attacks barely appear in the training set. Passing 10 million raw logs into TabPFN-4 lets the model see those rare attacks directly without downsampling or synthetic oversampling.

## Dataset & setup

I used the public **CSE-CIC-IDS2018** intrusion detection dataset ([UNB CIC overview](https://www.unb.ca/cic/datasets/ids-2018.html) · [public AWS Open Data mirror](https://registry.opendata.aws/cse-cic-ids2018/)), which has **16.2 million network flows** across **15 classes** (normal traffic + 14 attack types).

[`preprocess.py`](preprocess.py) downloads all 10 CSVs (~6.9 GB) and cleans them with DuckDB (removes mid-file header lines, converts `"Infinity"`/`"NaN"` strings to nulls, drops IP/ID/Timestamp columns and 8 all-zero columns → **70 numeric features**) into a stratified 80/20 split (`seed=42`): a **10M-row** shuffled training pool and a fixed **51,529-row** test set.

Here is how often the 5 rarest attacks appear in nested `100k ⊂ 500k ⊂ 10M` slices:

| Attack type | In 100k rows | In 500k rows | In 10M rows |
|---|---:|---:|---:|
| SQL Injection | 0 | 1 | 53 |
| Brute Force -XSS | 1 | 10 | 140 |
| Brute Force -Web | 2 | 18 | 364 |
| DDOS attack-LOIC-UDP | 6 | 52 | 1,069 |
| DoS attacks-Slowloris | 80 | 356 | 6,795 |

On the exact same held-out test set, I compared **TabPFN-4** (`v4_default`, API) at `100k`, `500k`, and `10M` rows against **TabPFN-3.5** (`v3.5_default`, API) and a tuned local CPU **XGBoost** (`max_delta_step=1`, 200 trees, depth 8) at `100k` and `500k` rows.

## Results

![Rare attacks caught by TabPFN-4](results/plots/02_rare_attacks_by_scale.png)

![Scaling and Speed](results/plots/01_scaling_and_speed.png)

![Best-scale model comparison](results/plots/03_model_comparison_best_scale.png)

### Accuracy, runtime, and hardware

| Model | Train rows | Accuracy | Macro-F1 (15 classes) | Avg recall (5 rarest) | Upload / fit | Predict | Total time | Hardware |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| XGBoost (tuned) | 100,000 | 98.36% | 0.6870 | 36.3% | 38.6s | 1.1s | 39.7s | Local CPU (2 cores, x86_64) |
| TabPFN-3.5 (default) | 100,000 | 98.39% | 0.7035 | 41.0% | 1.7s | 52.6s | 54.3s | Prior Labs API (`v3.5_default`) |
| TabPFN-4 (default) | 100,000 | 98.38% | 0.7412 | 50.6% | 3.9s | 11.7s | 15.5s | Prior Labs API (`v4_default`) |
| XGBoost (tuned) | 500,000 | 98.42% | 0.7615 | 52.5% | 212.3s | 1.3s | 213.7s | Local CPU (2 cores, x86_64) |
| TabPFN-3.5 (default) | 500,000 | 98.40% | 0.7895 | 62.8% | 7.2s | 516.0s | 523.2s | Prior Labs API (`v3.5_default`) |
| TabPFN-4 (default) | 500,000 | 98.42% | 0.8037 | 71.9% | 10.0s | 33.1s | 43.1s | Prior Labs API (`v4_default`) |
| **TabPFN-4 (default)** | **10,000,000** | **98.42%** | **0.8592** | **83.6%** | **99.9s** | **1,482.2s** | **26.4 min** | Prior Labs API (`v4_default`) |

*Timings:* Upload/fit and local XGBoost were timed with `time.perf_counter()` (Ubuntu 24.04, 2-core CPU, 8 GB RAM); TabPFN GPU predict times use `last_predict_timings['predict_s']`. Raw logs are in [`results/summary.csv`](results/summary.csv) and [`results/benchmark_results.json`](results/benchmark_results.json).

### Recall on the 5 rarest attacks

| Model | Train rows | SQL Injection | Brute Force -XSS | Brute Force -Web | DDOS attack-LOIC-UDP | DoS attacks-Slowloris |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost (tuned) | 100k | 0.0% (`n=0`) | 0.0% (`n=1`) | 0.0% (`n=2`) | 84.4% (`n=6`) | 96.9% (`n=80`) |
| TabPFN-3.5 | 100k | 0.0% (`n=0`) | 0.0% (`n=1`) | 19.5% (`n=2`) | 87.6% (`n=6`) | 97.9% (`n=80`) |
| TabPFN-4 | 100k | 0.0% (`n=0`) | 34.8% (`n=1`) | 19.5% (`n=2`) | 98.8% (`n=6`) | 100.0% (`n=80`) |
| XGBoost (tuned) | 500k | 0.0% (`n=1`) | 60.9% (`n=10`) | 18.7% (`n=18`) | 83.2% (`n=52`) | 99.6% (`n=356`) |
| TabPFN-3.5 | 500k | 0.0% (`n=1`) | 71.7% (`n=10`) | 46.3% (`n=18`) | 96.0% (`n=52`) | 100.0% (`n=356`) |
| TabPFN-4 | 500k | 0.0% (`n=1`) | 95.7% (`n=10`) | 68.3% (`n=18`) | 95.7% (`n=52`) | 100.0% (`n=356`) |
| **TabPFN-4** | **10M** | **72.2%** (`n=53`) | **100.0%** (`n=140`) | **80.5%** (`n=364`) | 65.0% (`n=1,069`) | **100.0%** (`n=6,795`) |

## Rerun in one command

```bash
pip install -r requirements.txt
export PRIORLABS_API_KEY="your_prior_labs_api_key"
python run.py
```

*(Run `python run.py --estimate-cost` first if you want to check API token usage before running.)*
