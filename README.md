# Finding Rare Cyberattacks in 10 Million Network Logs with TabPFN-4

This is my entry for **Advent of TabPFN-4 (Day 1 — Track 1: Apply it)**.

## The problem

If you monitor network traffic for a company, almost everything going over the wire is normal traffic. Serious, targeted attacks like SQL injection or cross-site scripting (XSS) might only show up a handful of times per million connections.

Normally, if a model can only handle 100,000 rows, you have to take a random sample of your logs. The catch is that once you sample down to 100k rows, the rarest attacks basically disappear from your training data. Your overall accuracy still looks great (~98.4%) because almost all traffic is benign, so it is easy to miss the fact that your detector is catching 0% of SQL injections.

Since TabPFN-4 can take up to **10 million rows in one pass**, I wanted to test a simple question: what happens if we stop sampling and just hand the model 10 million raw network logs as-is, with default settings and no oversampling tricks?

## The dataset

I used the public **CSE-CIC-IDS2018** intrusion detection dataset created by the Canadian Institute for Cybersecurity:

- **Dataset overview:** [UNB CIC IDS-2018 page](https://www.unb.ca/cic/datasets/ids-2018.html)
- **Public download mirror (no login required):** [AWS Open Data Registry (`s3://cse-cic-ids2018`)](https://registry.opendata.aws/cse-cic-ids2018/)

Across all 10 days of processed CSV files, there are **16.2 million network flows** labeled into **15 classes** (normal `Benign` traffic plus 14 attack types, including DDoS, botnets, brute force, infiltration, XSS, and SQL injection).

To see how rare the smallest attacks really are, here is how many times the 5 rarest attacks show up in a realistic random slice of the data:

| Attack type | In 100k rows | In 500k rows | In 10M rows |
|---|---:|---:|---:|
| SQL Injection | 0 | 1 | 53 |
| Brute Force -XSS | 1 | 10 | 140 |
| Brute Force -Web | 2 | 18 | 364 |
| DDOS attack-LOIC-UDP | 6 | 52 | 1,069 |
| DoS attacks-Slowloris | 80 | 356 | 6,795 |

At 100k rows, SQL injection does not appear once. At 10M rows, the model actually has 53 real examples to learn from.

## How I set up the experiment

Before running any models, I cleaned all 10 CSV files with DuckDB so everything fits comfortably in memory on a normal machine:

- Removed duplicate header lines that appear mid-file in a few of the raw CSVs.
- Replaced `"Infinity"` and `"NaN"` text values in byte/packet rate columns with standard missing values.
- Dropped `Flow ID`, `Src IP`, `Src Port`, `Dst IP`, and `Timestamp` so the models cannot cheat by memorizing IPs or time windows, and dropped 8 columns that were always zero. That leaves **70 numeric flow features**.
- Split the dataset 80/20 stratified by class (fixed seed `42`). From the 20% holdout, I built a fixed test set of **51,529 rows** (40,000 random flows to measure realistic overall accuracy and false-alarm rates, plus up to 1,000 held-out rows per class so every rare attack has real test support).
- Shuffled the training side once and took nested prefixes of **100k**, **500k**, and **10M** rows (`100k ⊂ 500k ⊂ 10M`) without changing the natural class ratios.

I compared three models on the exact same held-out test set:

1. **TabPFN-4** (`v4_default`, hosted API) at `100k`, `500k`, and `10M` rows — completely default settings.
2. **TabPFN-3.5** (`v3.5_default`, hosted API) at `100k` and `500k` rows — default settings (it caps at 1M rows and already took almost 9 minutes at 500k).
3. **XGBoost** (`hist` tree method, local 2-core CPU) at `100k` and `500k` rows. Note: plain default XGBoost and LightGBM actually diverged on this 100,000:1 class imbalance, so I added `max_delta_step=1` and tuned the learning rate (`0.1`, 200 trees, depth 8) to make it a fair baseline.

## Results

### Scaling accuracy and speed

![Scaling and Speed](results/plots/01_scaling_and_speed.png)

### Per-attack recall from 100k to 10M rows

This is the main chart of the project. Each row is a traffic class (rarest at the top, normal traffic at the bottom), and each cell shows the % of held-out test attacks TabPFN-4 caught along with how many training rows it saw (`n`):

![Per-attack recall heatmap](results/plots/02_rare_attack_heatmap.png)

### Best-scale comparison across models

![Best-scale model comparison](results/plots/03_model_comparison_best_scale.png)

### Full numbers (metrics, runtime, and hardware)

| Model | Train rows | Overall acc | Macro-F1 (15 classes) | Avg recall on 5 rarest attacks | Recall @ 0.1% false alarms | Upload / fit time | Predict time | Total time | Hardware |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| XGBoost (tuned) | 100,000 | 98.36% | 0.6870 | 36.3% | 94.1% | 38.6s | 1.1s | 39.7s | Local CPU (2 cores, x86_64) |
| TabPFN-3.5 (default) | 100,000 | 98.39% | 0.7035 | 41.0% | 94.3% | 1.7s | 52.6s | 54.3s | Prior Labs API (`v3.5_default`) |
| TabPFN-4 (default) | 100,000 | 98.38% | 0.7412 | 50.6% | 94.3% | 3.9s | 11.7s | 15.5s | Prior Labs API (`v4_default`) |
| XGBoost (tuned) | 500,000 | 98.42% | 0.7615 | 52.5% | 94.3% | 212.3s | 1.3s | 213.7s | Local CPU (2 cores, x86_64) |
| TabPFN-3.5 (default) | 500,000 | 98.40% | 0.7895 | 62.8% | 94.3% | 7.2s | 516.0s | 523.2s | Prior Labs API (`v3.5_default`) |
| TabPFN-4 (default) | 500,000 | 98.42% | 0.8037 | 71.9% | 94.3% | 10.0s | 33.1s | 43.1s | Prior Labs API (`v4_default`) |
| **TabPFN-4 (default)** | **10,000,000** | **98.42%** | **0.8592** | **83.6%** | **94.4%** | **99.9s** | **1,482.2s** | **26.4 min** | Prior Labs API (`v4_default`) |

*(How timings were measured: for TabPFN, `Upload / fit time` is wall-clock `time.perf_counter()` including Parquet upload, and `Predict time` is the server-reported GPU time from `last_predict_timings['predict_s']`—or wall-clock polling for smaller runs. For XGBoost, fit and predict were timed with `time.perf_counter()` on the same Ubuntu 24.04 machine: 2-core x86_64 CPU, 8 GB RAM. Full raw logs and per-class numbers are saved in `results/benchmark_results.json` and `results/summary.csv`.)*

### Closer look at the 5 rarest attacks

| Model | Train rows | SQL Injection | Brute Force -XSS | Brute Force -Web | DDOS attack-LOIC-UDP | DoS attacks-Slowloris |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost (tuned) | 100k | 0.0% (`n=0`) | 0.0% (`n=1`) | 0.0% (`n=2`) | 84.4% (`n=6`) | 96.9% (`n=80`) |
| TabPFN-3.5 | 100k | 0.0% (`n=0`) | 0.0% (`n=1`) | 19.5% (`n=2`) | 87.6% (`n=6`) | 97.9% (`n=80`) |
| TabPFN-4 | 100k | 0.0% (`n=0`) | 34.8% (`n=1`) | 19.5% (`n=2`) | 98.8% (`n=6`) | 100.0% (`n=80`) |
| XGBoost (tuned) | 500k | 0.0% (`n=1`) | 60.9% (`n=10`) | 18.7% (`n=18`) | 83.2% (`n=52`) | 99.6% (`n=356`) |
| TabPFN-3.5 | 500k | 0.0% (`n=1`) | 71.7% (`n=10`) | 46.3% (`n=18`) | 96.0% (`n=52`) | 100.0% (`n=356`) |
| TabPFN-4 | 500k | 0.0% (`n=1`) | 95.7% (`n=10`) | 68.3% (`n=18`) | 95.7% (`n=52`) | 100.0% (`n=356`) |
| **TabPFN-4** | **10M** | **72.2%** (`n=53`) | **100.0%** (`n=140`) | **80.5%** (`n=364`) | 65.0% (`n=1,069`) | **100.0%** (`n=6,795`) |

## What worked — and what didn't

**What stood out:**
- **Overall accuracy was misleading.** Accuracy barely moved between 100k and 10M rows (98.38% vs 98.42%), yet scaling to 10M rows took SQL Injection from completely missed (0%) to 72.2% caught (81.2% F1), pushed XSS to 100%, and lifted Web Brute Force from 19.5% to 80.5%.
- **Big speed jump over TabPFN-3.5.** At 500k rows, TabPFN-3.5 took almost 9 minutes (523s). TabPFN-4 ran the exact same data in 43 seconds — about **12× faster** — while scoring 9 points higher on rare-attack recall.
- **Worked out of the box.** Even with 1 single XSS example at 100k rows, TabPFN-4 caught 34.8% of held-out XSS attacks while both XGBoost and TabPFN-3.5 caught 0%. And unlike XGBoost/LightGBM, it never needed manual stability tuning to handle the extreme imbalance.

**Honest caveats:**
- **More rows did not fix `Infilteration`.** Even with 100,026 training rows at 10M, `Infilteration` recall stayed around 3.6% across all models. In this dataset, infiltration traffic happens mostly on the host and looks almost identical to benign traffic at the network-flow level — more rows cannot make up for missing host logs.
- **`DDOS attack-LOIC-UDP` dipped at 10M.** Recall on LOIC-UDP dropped from 95.7% at 500k to 65.0% at 10M (though precision stayed at 100%, so F1 was 78.8%), likely because the benign and LOIC-HTTP classes become so large at 10M rows. Passing `sample_weight` in TabPFN-4 would be a natural next thing to try here.
- **Runtime trade-off.** Passing 10M rows × 70 columns took ~26.4 minutes total (1.7 min upload + 24.7 min GPU inference). That is great for a batch or nightly model, while local XGBoost is still much faster (~1.3s) if you need repeated low-latency scoring without caching.

## How to rerun everything in one command

Everything downloads straight from public AWS Open Data (no logins or Kaggle keys needed):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export PRIORLABS_API_KEY="your_prior_labs_api_key"
python run.py reproduce
```

`python run.py reproduce` runs the whole pipeline end-to-end: downloads all 10 CSVs (~6.9 GB), cleans and builds the deterministic `seed=42` splits in DuckDB, runs TabPFN-4 (`100k`, `500k`, `10M`), TabPFN-3.5 (`100k`, `500k`), and tuned XGBoost (`100k`, `500k`), saves all metrics, and regenerates all three plots.

If you want to check API token usage *before* spending any credits, you can also run a free dry run first:

```bash
python run.py download
python run.py prepare
python run.py estimate-cost --scales 100000,500000,10000000
```
