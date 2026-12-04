# Detecting Rare Cyberattacks in 10 Million Network Logs with TabPFN-4

This is my entry for **Advent of TabPFN-4 (Day 1 — Track 1: Apply it)**.

The use case is network intrusion detection on real traffic logs. In production network traffic, almost every connection is normal, while targeted attacks like **SQL injection**, **XSS**, and **web brute-force logins** show up only a few times per million rows. Missing even one can lead to a data breach or downtime.

When models force you to sample down to 100k rows, overall accuracy still looks like ~98.4%, hiding the fact that the rarest attacks barely appear in the training data. Here I pass **10 million real network logs** directly into **TabPFN-4** (comparing `100k`, `500k`, and `10M` rows against **TabPFN-3.5** and **XGBoost**) without downsampling or generating synthetic rows.

- Walkthrough notebook: [`walkthrough.ipynb`](walkthrough.ipynb)
- Data download & cleaning script: [`preprocess.py`](preprocess.py)
- One-command runner: [`run.py`](run.py)

## Dataset & setup

I used the public **CSE-CIC-IDS2018** intrusion detection dataset ([UNB CIC overview](https://www.unb.ca/cic/datasets/ids-2018.html) · [public AWS Open Data mirror](https://registry.opendata.aws/cse-cic-ids2018/)). It contains **16.2 million network flows** across **15 traffic types** (normal traffic plus 14 attack types).

[`preprocess.py`](preprocess.py) downloads all 10 CSV files (~6.9 GB) and cleans them with DuckDB — removing duplicate mid-file headers, fixing `"Infinity"`/`"NaN"` strings, dropping IP/ID/timestamp columns and 8 all-zero columns (leaving **70 numeric features**) — and splits the data 80/20 (`seed=42`) into a **10M-row** training pool and a fixed **51,529-row** test set.

In realistic random slices of the training data, here is how many examples of the rarest attacks actually appear:

| Attack type | In 100k rows | In 500k rows | In 10M rows |
|---|---:|---:|---:|
| SQL Injection | 0 | 1 | 53 |
| Brute Force -XSS | 1 | 10 | 140 |
| Brute Force -Web | 2 | 18 | 364 |

On the exact same held-out test set, I compared **TabPFN-4** (`v4_default`, hosted API) at `100k`, `500k`, and `10M` rows against **TabPFN-3.5** (`v3.5_default`, hosted API) and a tuned local CPU **XGBoost** (`max_delta_step=1`, 200 trees, depth 8) at `100k` and `500k` rows.

## Results

![Rare attacks caught by TabPFN-4](results/plots/02_rare_attacks_by_scale.png)

![Scaling and Speed](results/plots/01_scaling_and_speed.png)

![Best-scale model comparison](results/plots/03_model_comparison_best_scale.png)

### Accuracy, runtime, and hardware

| Model | Train rows | Accuracy | Macro-F1 | Rare attacks caught (avg) | Upload / fit | Predict | Total time | Hardware |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| XGBoost (tuned) | 100,000 | 98.36% | 0.6870 | 36.3% | 38.6s | 1.1s | 39.7s | Local CPU (2 cores, x86_64) |
| TabPFN-3.5 (default) | 100,000 | 98.39% | 0.7035 | 41.0% | 1.7s | 52.6s | 54.3s | Prior Labs API (`v3.5_default`) |
| TabPFN-4 (default) | 100,000 | 98.38% | 0.7412 | 50.6% | 3.9s | 11.7s | 15.5s | Prior Labs API (`v4_default`) |
| XGBoost (tuned) | 500,000 | 98.42% | 0.7615 | 52.5% | 212.3s | 1.3s | 213.7s | Local CPU (2 cores, x86_64) |
| TabPFN-3.5 (default) | 500,000 | 98.40% | 0.7895 | 62.8% | 7.2s | 516.0s | 523.2s | Prior Labs API (`v3.5_default`) |
| TabPFN-4 (default) | 500,000 | 98.42% | 0.8037 | 71.9% | 10.0s | 33.1s | 43.1s | Prior Labs API (`v4_default`) |
| **TabPFN-4 (default)** | **10,000,000** | **98.42%** | **0.8592** | **83.6%** | **99.9s** | **1,482.2s** | **26.4 min** | Prior Labs API (`v4_default`) |

*Timings:* Upload/fit and local XGBoost were timed with `time.perf_counter()` (Ubuntu 24.04, 2-core CPU, 8 GB RAM); TabPFN GPU predict times use `last_predict_timings['predict_s']`. Full raw outputs are in [`results/summary.csv`](results/summary.csv) and [`results/benchmark_results.json`](results/benchmark_results.json).

## Rerun in one command

```bash
pip install -r requirements.txt
export PRIORLABS_API_KEY="your_prior_labs_api_key"
python run.py
```
