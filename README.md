# Detecting Rare Cyberattacks in 10 Million Network Logs with TabPFN-4

This is my entry for **Advent of TabPFN-4 (Day 1 — Track 1: Apply it)**.

On the same held-out test set, TabPFN-4's average detection rate across the five rarest attack types rose from **50.6%** at 100k training flows to **83.6%** at 10M, while overall accuracy on the uniform test subset stayed near **98.4%**. **SQL Injection** detections rose from **0 of 18** at 100k to **13 of 18** at 10M.

![Rare attacks caught by TabPFN-4](results/plots/02_rare_attacks_by_scale.png)

- **Start here (no API key needed):** [`walkthrough.ipynb`](walkthrough.ipynb) displays the cleaned data checks, saved results, and all charts inline.
- **Data download & cleaning script:** [`preprocess.py`](preprocess.py)
- **Benchmark runner:** [`run.py`](run.py)

## The use case

In real network logs, almost every connection is normal traffic, while targeted attacks like **SQL injection**, **XSS**, and **web brute-force logins** appear only a few times per million rows. Missing even one can lead to a data breach or downtime.

When models force you to shrink the dataset to 100k rows, overall accuracy still looks like ~98.4%, hiding the fact that the rarest attacks barely appear in training. Here I pass **all 10M rows in the prepared training pool (capped at TabPFN-4's 10M-row limit after the stratified split)** directly into **TabPFN-4**, without generating synthetic rows.

## Dataset & setup

I used the public **CSE-CIC-IDS2018** intrusion detection dataset ([UNB CIC overview](https://www.unb.ca/cic/datasets/ids-2018.html) · [public AWS Open Data mirror](https://registry.opendata.aws/cse-cic-ids2018/)), which has **16.2 million network flows** across **15 traffic types** (normal traffic plus 14 attack types).

[`preprocess.py`](preprocess.py) downloads all 10 CSV files (~6.9 GB) and cleans them with DuckDB (removes duplicate mid-file headers, fixes `"Infinity"`/`"NaN"` strings, drops IP/ID/timestamp columns and 8 all-zero columns → **70 numeric features**). It then creates a stratified 80/20 split (`seed=42`) of **held-out flows from the same 10 capture days**: a shuffled training pool **capped at 10,000,000 rows after the split** and a fixed **51,529-row** test set (40,000 uniform flows for realistic accuracy, plus up to 1,000 held-out flows per class so rare attacks keep their full test support).

In realistic random slices of the training pool, here is how many examples of the rarest attacks appear:

| Attack type | In 100k rows | In 500k rows | In 10M rows |
|---|---:|---:|---:|
| SQL Injection | 0 | 1 | 53 |
| Brute Force -XSS | 1 | 10 | 140 |
| Brute Force -Web | 2 | 18 | 364 |

All models were scored on the exact same held-out test set:
- **Head-to-head at 500k rows:** **TabPFN-4** (`v4_default`, hosted API) vs. **TabPFN-3.5** (`v3.5_default`, hosted API) vs. tuned local CPU **XGBoost** (`max_delta_step=1`, 200 trees, depth 8).
- **Scaling with TabPFN-4:** `100k → 500k → 10M` rows using all 10M rows in the prepared training pool.

## Results

![Scaling and Speed](results/plots/01_scaling_and_speed.png)

![Best-scale model comparison](results/plots/03_model_comparison_best_scale.png)

### Accuracy, runtime, and hardware

| Model | Train rows | Accuracy | Rare attacks caught (avg) | Upload / fit | Predict | Total time | Hardware |
|---|---:|---:|---:|---:|---:|---:|---|
| XGBoost (tuned) | 100,000 | 98.36% | 36.3% | 38.6s | 1.1s | 39.7s | Local CPU (2 cores, x86_64) |
| TabPFN-3.5 (default) | 100,000 | 98.39% | 41.0% | 1.7s | 52.6s | 54.3s | Prior Labs API (`v3.5_default`) |
| TabPFN-4 (default) | 100,000 | 98.38% | 50.6% | 3.9s | 11.7s | 15.5s | Prior Labs API (`v4_default`) |
| XGBoost (tuned) | 500,000 | 98.42% | 52.5% | 212.3s | 1.3s | 213.7s | Local CPU (2 cores, x86_64) |
| TabPFN-3.5 (default) | 500,000 | 98.40% | 62.8% | 7.2s | 516.0s | 523.2s | Prior Labs API (`v3.5_default`) |
| TabPFN-4 (default) | 500,000 | 98.42% | 71.9% | 10.0s | 33.1s | 43.1s | Prior Labs API (`v4_default`) |
| **TabPFN-4 (default)** | **10,000,000** | **98.42%** | **83.6%** | **99.9s** | **1,482.2s** | **26.4 min** | Prior Labs API (`v4_default`) |

At the shared **500k** scale, TabPFN-4 is **12× faster than TabPFN-3.5** in recorded total time (`43.1s` vs. `523.2s`) while catching **+9.1 points** more rare attacks (`71.9%` vs. `62.8%`), and beats tuned XGBoost by **+19.4 points** (`71.9%` vs. `52.5%`). Scaling TabPFN-4 to all **10M** rows in the prepared training pool lifts rare-attack detection further to **83.6%**.

*Timings:* Hosted totals combine client-side upload/fit (`time.perf_counter()`) with server-reported GPU prediction time (`last_predict_timings['predict_s']`). Local XGBoost fit and predict were timed with `time.perf_counter()` (Ubuntu 24.04, 2-core CPU, 8 GB RAM). Full raw outputs are in [`results/summary.csv`](results/summary.csv) and [`results/benchmark_results.json`](results/benchmark_results.json).

## Rerun the benchmarks

Because the saved runs are checked into `results/benchmark_results.json`, `python run.py` skips completed runs by default and regenerates the plots. To rerun all 7 benchmarks (ignoring saved JSON results while reusing any cached local Parquet files or server checkpoints unless deleted):

```bash
pip install -r requirements.txt
export PRIORLABS_API_KEY="your_prior_labs_api_key"
python run.py --fresh
```
