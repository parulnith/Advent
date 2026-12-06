# Detecting Rare Cyberattacks in 10 Million Network Logs with TabPFN-4

This is my entry for **Advent of TabPFN-4 (Day 1, Track 1: Apply it)**.

The use case is network intrusion detection on enterprise traffic logs using the public **CSE-CIC-IDS2018** dataset (16.2 million network flows). In enterprise traffic, almost every connection is normal, while targeted attacks like SQL injection, XSS, and web brute-force logins appear only a few times per million rows. Missing even one of these attacks can lead to a data breach or downtime. In this experiment, sampling the dataset down to 100k rows did not lower overall accuracy (it stayed close to 98.4%), which can create a false assumption that a smaller sample is enough while hiding the fact that the rarest attacks barely appear in training.

Instead of sampling down to 100k rows, I passed all **10M rows** in the prepared training pool (TabPFN-4's 10M-row limit after the stratified split) directly to **TabPFN-4** with default settings. On the same held-out test set, average detection across the five rarest attacks (`SQL Injection`, `Brute Force -XSS`, `Brute Force -Web`, `DDOS attack-LOIC-UDP`, and `DoS attacks-Slowloris`) rose from **50.6%** at 100k rows to **83.5%** at 10M, while overall accuracy stayed near **98.4%**. SQL Injection detections went from **0 of 18** at 100k (and **7 of 18** at 1M) to **13 of 18** at 10M.

At **1M rows** (TabPFN-3.5's maximum context), TabPFN-4 is **24x faster** than TabPFN-3.5 (`74.4s` vs. `29.4 min`) and catches more rare attacks (`81.7%` vs. `78.2%`, and `61.1%` for hand-tuned XGBoost). On **10M rows**, TabPFN-4 (`26.4 min`) still finishes faster than TabPFN-3.5 on 1M rows (`29.4 min`).

![Advent of TabPFN-4 Day 1 summary](results/plots/summary_card.png)

*Pausable video version:* [`results/plots/summary.mp4`](results/plots/summary.mp4)

- **Start here (no API key needed):** [`walkthrough.ipynb`](walkthrough.ipynb) shows the cleaned data sample, the `tabpfn_client` code, saved results, and all charts inline.
- **Data download & cleaning script:** [`preprocess.py`](preprocess.py)
- **Benchmark runner:** [`run.py`](run.py)

## Dataset and setup

I used the public **CSE-CIC-IDS2018** intrusion detection dataset ([UNB CIC overview](https://www.unb.ca/cic/datasets/ids-2018.html) | [AWS Open Data mirror](https://registry.opendata.aws/cse-cic-ids2018/)), created by the Communications Security Establishment (CSE) and the Canadian Institute for Cybersecurity (CIC) on an AWS enterprise testbed (420 victim machines, 30 servers, and 50 attacker machines). Each row represents one network connection ("flow") summarized by CICFlowMeter-V3 into numeric traffic statistics (destination port, protocol, flow duration, packet counts and sizes, inter-arrival times, and TCP flags) along with a `Label` (`Benign` or one of 14 attack types).

Across all 10 daily CSV files (~6.9 GB total, 16,232,942 cleaned flows):

| # | Capture Day File | Size | Cleaned Rows | Attacks Captured |
|---|---|---:|---:|---|
| 1 | `Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv` | 358 MB | 1,048,575 | `FTP-BruteForce`, `SSH-Bruteforce` |
| 2 | `Thursday-15-02-2018_TrafficForML_CICFlowMeter.csv` | 376 MB | 1,048,575 | `DoS attacks-GoldenEye`, `DoS attacks-Slowloris` |
| 3 | `Friday-16-02-2018_TrafficForML_CICFlowMeter.csv` | 334 MB | 1,048,574 | `DoS attacks-SlowHTTPTest`, `DoS attacks-Hulk` |
| 4 | `Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv` | 4.05 GB | 7,948,747 | `DDoS attacks-LOIC-HTTP` |
| 5 | `Wednesday-21-02-2018_TrafficForML_CICFlowMeter.csv` | 329 MB | 1,048,575 | `DDOS attack-LOIC-UDP`, `DDOS attack-HOIC` |
| 6 | `Thursday-22-02-2018_TrafficForML_CICFlowMeter.csv` | 383 MB | 1,048,575 | `Brute Force -Web`, `Brute Force -XSS`, `SQL Injection` |
| 7 | `Friday-23-02-2018_TrafficForML_CICFlowMeter.csv` | 383 MB | 1,048,575 | `Brute Force -Web`, `Brute Force -XSS`, `SQL Injection` |
| 8 | `Wednesday-28-02-2018_TrafficForML_CICFlowMeter.csv` | 209 MB | 613,071 | `Infilteration` |
| 9 | `Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv` | 108 MB | 331,100 | `Infilteration` |
| 10 | `Friday-02-03-2018_TrafficForML_CICFlowMeter.csv` | 352 MB | 1,048,575 | `Bot` |

[`preprocess.py`](preprocess.py) downloads all 10 CSV files and cleans them using DuckDB. It removes duplicate mid-file header rows, converts `"Infinity"` and `"NaN"` strings to missing values, and drops IP, Flow ID, and timestamp columns along with 8 all-zero columns, leaving **70 numeric features**. It then creates a stratified 80/20 split (`seed=42`) of held-out flows from the same 10 capture days: a shuffled training pool capped at **10,000,000 rows** after the split, and a fixed **51,529-row** test set (40,000 uniform flows for realistic accuracy, plus up to 1,000 held-out flows per class so rare attacks keep their full test support).

In realistic random slices of the training pool, here is how many times the three rarest attacks appear:

| Attack type | In 100k rows | In 500k rows | In 1M rows | In 10M rows |
|---|---:|---:|---:|---:|
| SQL Injection | 0 | 1 | 4 | 53 |
| Brute Force -XSS | 1 | 10 | 13 | 140 |
| Brute Force -Web | 2 | 18 | 46 | 364 |

Following the nested-slice benchmark structure from Prior Labs' [Get Started with TabPFN-4 cookbook](https://docs.priorlabs.ai/cookbook/tabpfn_4_vs_baselines), every model was evaluated on the exact same held-out test set:
- **Head-to-head at 100k, 500k, and 1M rows:** **TabPFN-4** (`v4_default`, hosted API), **TabPFN-3.5** (`v3.5_default`, hosted API), and a hand-tuned local CPU **XGBoost** (`max_delta_step=1`, 200 trees, depth 8). 1M rows is TabPFN-3.5's maximum supported row limit (where it already took 29.4 min, while local 2-core CPU XGBoost took 7.9 min).
- **Scaling with TabPFN-4:** `100k`, `500k`, `1M`, and all `10M` rows in the prepared training pool.

## Results

![Scaling and Speed](results/plots/01_scaling_and_speed.png)

![Rare attacks caught by TabPFN-4](results/plots/02_rare_attacks_by_scale.png)

![Model comparison: same 1M rows vs TabPFN-4 at 10M](results/plots/03_model_comparison_best_scale.png)

### Accuracy, runtime, and hardware

| Model | Train rows | Accuracy | Rare attacks caught (avg) | Upload / fit | Predict | Total time | Hardware |
|---|---:|---:|---:|---:|---:|---:|---|
| XGBoost (hand-tuned) | 100,000 | 98.36% | 36.3% | 38.6s | 1.1s | 39.7s | Local CPU (2 cores, x86_64) |
| TabPFN-3.5 (default) | 100,000 | 98.39% | 41.0% | 1.7s | 52.6s | 54.3s | Prior Labs API (`v3.5_default`) |
| TabPFN-4 (default) | 100,000 | 98.38% | 50.6% | 3.9s | 11.7s | 15.5s | Prior Labs API (`v4_default`) |
| XGBoost (hand-tuned) | 500,000 | 98.42% | 52.5% | 212.3s | 1.3s | 213.7s | Local CPU (2 cores, x86_64) |
| TabPFN-3.5 (default) | 500,000 | 98.41% | 62.8% | 7.2s | 516.0s | 523.2s | Prior Labs API (`v3.5_default`) |
| TabPFN-4 (default) | 500,000 | 98.42% | 71.9% | 10.0s | 33.1s | 43.1s | Prior Labs API (`v4_default`) |
| XGBoost (hand-tuned) | 1,000,000 | 98.41% | 61.1% | 471.4s | 1.5s | 7.9 min | Local CPU (2 cores, x86_64) |
| TabPFN-3.5 (default) | 1,000,000 | 98.41% | 78.2% | 10.4s | 1,752.9s | 29.4 min | Prior Labs API (`v3.5_default`) |
| TabPFN-4 (default) | 1,000,000 | 98.41% | 81.7% | 15.2s | 59.2s | 74.4s | Prior Labs API (`v4_default`) |
| **TabPFN-4 (default)** | **10,000,000** | **98.42%** | **83.5%** | **99.9s** | **1,482.2s** | **26.4 min** | Prior Labs API (`v4_default`) |

At **1M rows** (TabPFN-3.5's limit), TabPFN-4 is **24x faster than TabPFN-3.5** (`74.4s` vs. `29.4 min`) while catching **3.5 points** more rare attacks (`81.7%` vs. `78.2%`), and it outperforms hand-tuned XGBoost by **20.6 points** (`81.7%` vs. `61.1%`, where XGBoost still catches `0 of 18` SQL Injections). Scaling TabPFN-4 to all **10M** rows lifts rare-attack detection further to **83.5%** (and SQL Injection from `7 of 18` to `13 of 18`), while still finishing faster than TabPFN-3.5 took on 1M rows (`26.4 min` vs. `29.4 min`).

*Timings:* Hosted totals combine client-side upload/fit (`time.perf_counter()`) with server-reported GPU prediction time (`last_predict_timings['predict_s']`). Local XGBoost fit and predict were timed with `time.perf_counter()` on Ubuntu 24.04 (2-core CPU, ~8 GB RAM). Full raw outputs are saved in [`results/summary.csv`](results/summary.csv) and [`results/benchmark_results.json`](results/benchmark_results.json).

## Limitations

- **Same-window split:** The held-out test set is drawn via a stratified random split across the same 10 capture days. Detection rates would likely be lower on future capture days or unseen network topologies.
- **Known dataset labeling noise:** CSE-CIC-IDS2018 contains known CICFlowMeter labeling quirks (for example, [`results/sample_flows.csv`](results/sample_flows.csv) includes a row labeled `Brute Force -Web` on UDP port 500).
- **Baseline scope:** XGBoost uses hand-picked settings (`max_delta_step=1`, 200 trees, depth 8) on 2 CPU cores rather than an exhaustive GPU hyperparameter search, and stops at 1M rows to match TabPFN-3.5's context limit.

## Rerun the benchmarks

Because the saved runs are checked into `results/benchmark_results.json`, `python run.py` skips completed runs by default and regenerates the plots. To rerun all 10 benchmarks (ignoring saved JSON results while reusing any cached local Parquet files or server checkpoints unless deleted):

```bash
pip install -r requirements.txt
export PRIORLABS_API_KEY="your_prior_labs_api_key"
python run.py --fresh
```

## References

- **CSE-CIC-IDS2018 Dataset:** Communications Security Establishment (CSE) and Canadian Institute for Cybersecurity (CIC), University of New Brunswick. Accessed from [AWS Open Data Registry](https://registry.opendata.aws/cse-cic-ids2018/) ([UNB CIC dataset page](https://www.unb.ca/cic/datasets/ids-2018.html)). Paper: Iman Sharafaldin, Arash Habibi Lashkari, and Ali A. Ghorbani, *"Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization"*, 4th International Conference on Information Systems Security and Privacy (ICISSP), 2018. Features extracted with CICFlowMeter-V3.
- **TabPFN and TabPFN-4:** Noah Hollmann, Samuel Müller, Lennart Purucker, Arjun Krishnakumar, Max Körfer, Shi Bin Hoo, Robin Tibor Schirrmeister, and Frank Hutter, *"Accurate predictions on small data with a tabular foundation model"*, Nature 637, 319-326 (2025). Prior Labs, [*TabPFN-4: The next step for predictive intelligence*](https://priorlabs.ai/technical-reports/tabpfn-4-preview) (2026) and [*Get Started with TabPFN-4* cookbook](https://docs.priorlabs.ai/cookbook/tabpfn_4_vs_baselines) (2026).
- **XGBoost:** Tianqi Chen and Carlos Guestrin, *"XGBoost: A Scalable Tree Boosting System"*, KDD 2016.
