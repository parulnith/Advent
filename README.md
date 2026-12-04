# Catching Ultra-Rare Cyberattacks at 10M-Row Scale with TabPFN-4

**Advent of TabPFN-4 — Door 01 ("Go Big with TabPFN-4") · Track 1: Apply It**

> **TL;DR:** On **16.2 million real network flows** ([CSE-CIC-IDS2018](https://registry.opendata.aws/cse-cic-ids2018/)), subsampling to 100k rows leaves models blind to targeted attacks like **SQL Injection (`0%` recall, `n=0`)** and **XSS Brute Force (`n=1`)**. Feeding **10,000,000 rows in a single TabPFN-4 context**—with default settings, zero SMOTE, and zero hyperparameter tuning—lifts **Multiclass Macro-F1 from `0.741 → 0.859` (+11.8 pts)**, **Ultra-Rare Attack Macro Recall from `50.6% → 83.6%` (+33.0 pts)**, and **SQL Injection recall from `0.0% → 72.2%` (`F1=81.2%`)**, while running **12.1× faster than TabPFN-3.5** at 500k rows (`43.1s` vs `523.2s`).

---

## Visual Summary

### 1. Scaling Quality & Sub-Quadratic Speed (`100k → 500k → 10M` Rows)
![Scaling and Speed](results/plots/01_scaling_and_speed.png)

### 2. Per-Attack Recall Heatmap: Blind at 100k → Detected at 10M
![Rare Attack Recall Heatmap](results/plots/02_rare_attack_heatmap.png)

### 3. Best-Scale Comparison Across Models
![Model Comparison](results/plots/03_model_comparison_best_scale.png)

---

## Benchmark Results (Fixed Held-Out Test Set: `51,529` Rows, `70` Features, `15` Classes)

| Model | Train Rows | Macro-F1 | Rare-Attack Recall | Rare-Attack F1 | Rare Detected (≥50%) | Uniform Acc | Binary PR-AUC | Bin Recall @ 0.1% FPR | Fit / Upload | Predict | Total Time | Hardware |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `xgboost_tuned` | 100,000 | 0.6870 | 36.3% | 37.9% | 2 / 5 | 98.36% | 0.9768 | 94.14% | 38.6s | 1.1s | 39.7s | Local CPU (2-core x86_64) |
| `tabpfn_3_5` (default) | 100,000 | 0.7035 | 41.0% | 44.2% | 2 / 5 | 98.39% | 0.9775 | 94.29% | 1.7s | 52.6s | 54.3s | Prior Labs API (`v3.5_default`) |
| **`tabpfn_4` (default)** | **100,000** | **0.7412** | **50.6%** | **55.4%** | **2 / 5** | 98.38% | 0.9783 | 94.28% | 3.9s | 11.7s | **15.5s** | Prior Labs API (`v4_default`) |
| `xgboost_tuned` | 500,000 | 0.7615 | 52.5% | 59.5% | 3 / 5 | 98.42% | 0.9792 | 94.34% | 212.3s | 1.3s | 213.7s | Local CPU (2-core x86_64) |
| `tabpfn_3_5` (default) | 500,000 | 0.7895 | 62.8% | 68.7% | 3 / 5 | 98.40% | 0.9796 | 94.32% | 7.2s | 516.0s | 523.2s | Prior Labs API (`v3.5_default`) |
| **`tabpfn_4` (default)** | **500,000** | **0.8037** | **71.9%** | **73.0%** | **4 / 5** | 98.42% | 0.9801 | 94.25% | 10.0s | 33.1s | **43.1s** | Prior Labs API (`v4_default`) |
| **`tabpfn_4` (default)** | **10,000,000** | **0.8592** | **83.6%** | **89.5%** | **5 / 5** | **98.42%** | **0.9828** | **94.41%** | 99.9s | 1,482.2s | **26.4 min** | Prior Labs API (`v4_default`) |

### Ultra-Rare Attack Recall Breakdown (5 Rarest Classes)

| Model | Train Rows | ★ SQL Injection | ★ Brute Force -XSS | ★ Brute Force -Web | ★ DDOS attack-LOIC-UDP | ★ DoS attacks-Slowloris |
|---|---:|---:|---:|---:|---:|---:|
| `xgboost_tuned` | 100,000 | 0.0% (`n=0`) | 0.0% (`n=1`) | 0.0% (`n=2`) | 84.4% (`n=6`) | 96.9% (`n=80`) |
| `tabpfn_3_5` | 100,000 | 0.0% (`n=0`) | 0.0% (`n=1`) | 19.5% (`n=2`) | 87.6% (`n=6`) | 97.9% (`n=80`) |
| `tabpfn_4` | 100,000 | 0.0% (`n=0`) | **34.8%** (`n=1`) | 19.5% (`n=2`) | **98.8%** (`n=6`) | **100.0%** (`n=80`) |
| `xgboost_tuned` | 500,000 | 0.0% (`n=1`) | 60.9% (`n=10`) | 18.7% (`n=18`) | 83.2% (`n=52`) | 99.6% (`n=356`) |
| `tabpfn_3_5` | 500,000 | 0.0% (`n=1`) | 71.7% (`n=10`) | 46.3% (`n=18`) | 96.0% (`n=52`) | 100.0% (`n=356`) |
| `tabpfn_4` | 500,000 | 0.0% (`n=1`) | **95.7%** (`n=10`) | **68.3%** (`n=18`) | 95.7% (`n=52`) | **100.0%** (`n=356`) |
| **`tabpfn_4`** | **10,000,000** | **72.2%** (`n=53`) | **100.0%** (`n=140`) | **80.5%** (`n=364`) | 65.0% (`n=1,069`) | **100.0%** (`n=6,795`) |

---

## Key Takeaways & Honest Reporting

1. **Overall accuracy hides total rare-attack blindness:** Uniform test accuracy barely moves from `98.36%` (`100k`) to `98.42%` (`10M`), yet scaling to 10M rows takes **SQL Injection** from `0% → 72.2%` (`81.2%` F1), **XSS** to `100.0%` F1, and **Web Brute Force** to `80.5%` recall (`87.6%` F1).
2. **One-shot in-context edge + 12.1× speedup over TabPFN-3.5:** At `100k` rows with **literally 1 training example** of XSS, both XGBoost and TabPFN-3.5 score `0%` recall while TabPFN-4 catches `34.8%`. At `500k` rows, TabPFN-4 is **12.1× faster than TabPFN-3.5** (`43.1s` vs `523.2s`) while scoring **+9.1 pts higher rare-attack recall**.
3. **Zero-tuning robustness vs. GBDT fragility under 100,000:1 imbalance:** During local prototyping, default untuned LightGBM and default XGBoost (at 1M rows) suffered softmax gradient divergence (`logloss 4.3–8.8`, `Rare-Recall = 0%`) until manually stabilized with `max_delta_step=1` and tuned learning rates. TabPFN-4 required zero tuning at every scale.
4. **Honest limitations observed:**
   - **Class-prior trade-off at 10M rows:** `DDOS attack-LOIC-UDP` recall dropped from `95.7%` (`500k`) to `65.0%` (`10M`, precision `100%`, F1 `78.8%`) as the massive benign/LOIC-HTTP prior grew—a strong motivation for testing TabPFN-4's `sample_weight` parameter (`tabpfn_4_weighted`).
   - **Feature ceiling on `Infilteration`:** Even with `100,026` training examples at `10M` rows, `Infilteration` remains at `3.6%` recall across models because CSE-CIC-IDS2018's host-level infiltration flows closely overlap benign network-flow statistics; more rows cannot substitute for missing host telemetry.
   - **Latency trade-off:** For ultra-low-latency scoring on small tables, local XGBoost inference (`~1.3s`) remains cheaper and faster to score repeatedly unless TabPFN-4's KV cache (`fit_mode="fit_with_cache"`) is used.

---

## Experimental Hygiene & Methodology
- **Source:** All 10 official CSE-CIC-IDS2018 ML-processed CSVs streamed from public AWS Open Data S3 (`s3://cse-cic-ids2018/Processed Traffic Data for ML Algorithms/`, no credentials needed).
- **DuckDB streaming cleanup:** Strips repeated mid-file header rows (`Label == 'Label'`), normalizes `Infinity`/`-Infinity`/`NaN` strings to `NULL`, removes `Flow ID`, `Src IP`, `Src Port`, `Dst IP`, and `Timestamp` to prevent temporal/IP leakage, and drops 8 constant/all-null columns (`78 → 70` features).
- **Deterministic nested splits (`seed=42`):** Stratified 80/20 split by class. Held-out `test.parquet` (`51,529` rows) unions a `40,000`-row uniform-prevalence SOC slice with up to `1,000` held-out rows per class (preserving 100% of rare-class test support). `train_pool.parquet` (`10,000,000` rows) is globally shuffled once so `100k ⊂ 500k ⊂ 10M` preserves realistic SOC traffic prevalence with zero oversampling.

---

## One-Command Reproduction

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Download all 10 public S3 CSVs (~6.9 GB) & build deterministic 10M/51.5k Parquet splits
python run.py download
python run.py prepare

# 2. Dry-run exact API token costs BEFORE spending credits
export PRIORLABS_API_KEY="your_prior_labs_api_key"
python run.py estimate-cost --scales 100000,500000,10000000

# 3. Run all benchmarks (resumes & checkpoints large server jobs automatically)
python run.py benchmark --models tabpfn_4 --scales 100000,500000,10000000
python run.py benchmark --models tabpfn_3_5,xgboost_tuned --scales 100000,500000

# 4. Regenerate plots & Markdown report tables
python run.py plot
python run.py report
```
