"""One-command runner: download, clean, benchmark TabPFN-4 / TabPFN-3.5 / XGBoost, and plot."""

import argparse
import gc
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score
from xgboost import XGBClassifier

from plot import make_plots
from preprocess import SEED, download_all, load_test, load_train_slice, prepare_splits

RESULTS_DIR = Path("results")
RESULTS_JSON = RESULTS_DIR / "benchmark_results.json"
SUMMARY_CSV = RESULTS_DIR / "summary.csv"

RARE_ATTACKS = [
    "SQL Injection",
    "Brute Force -XSS",
    "Brute Force -Web",
    "DDOS attack-LOIC-UDP",
    "DoS attacks-Slowloris",
]

EXPERIMENT_PLAN = [
    ("tabpfn_4", 100_000),
    ("tabpfn_4", 500_000),
    ("tabpfn_4", 10_000_000),
    ("tabpfn_3_5", 100_000),
    ("tabpfn_3_5", 500_000),
    ("xgboost_tuned", 100_000),
    ("xgboost_tuned", 500_000),
]


def init_tabpfn():
    import tabpfn_client

    key = os.environ.get("PRIORLABS_API_KEY", "").strip()
    if key:
        os.environ["TABPFN_TOKEN"] = key
    tabpfn_client.init(use_server=True)
    return tabpfn_client


def run_model(model_name, X_train, y_train, X_test, n_classes):
    # Remap present classes to 0..K-1 so small slices with unseen rare classes never error
    present, y_mapped = np.unique(y_train, return_inverse=True)
    y_mapped = y_mapped.astype(np.int32)

    if model_name == "xgboost_tuned":
        clf = XGBClassifier(
            objective="multi:softprob",
            num_class=len(present),
            n_estimators=200,
            max_depth=8,
            learning_rate=0.1,
            max_delta_step=1,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=2,
            tree_method="hist",
            n_jobs=-1,
            random_state=SEED,
            eval_metric="mlogloss",
        )
        t0 = time.perf_counter()
        clf.fit(X_train, y_mapped)
        t1 = time.perf_counter()
        proba_small = clf.predict_proba(X_test)
        t2 = time.perf_counter()

        proba = np.zeros((len(X_test), n_classes), dtype=np.float32)
        proba[:, present] = proba_small
        hw = f"Local CPU ({os.cpu_count()} cores, {platform.machine()})"
        return proba, t1 - t0, t2 - t1, hw

    # Hosted TabPFN-4 or TabPFN-3.5 via Prior Labs API (checkpoints large async jobs safely)
    tabpfn_client = init_tabpfn()
    model_path = "v4_default" if model_name == "tabpfn_4" else "v3.5_default"
    ckpt = RESULTS_DIR / "checkpoints" / f"{model_name}_{len(X_train)}.json"
    ckpt.parent.mkdir(parents=True, exist_ok=True)

    if ckpt.exists():
        clf = tabpfn_client.TabPFNClassifier.load_model(ckpt)
        fit_s = 0.0
    else:
        clf = tabpfn_client.TabPFNClassifier(model_path=model_path, random_state=SEED)
        t0 = time.perf_counter()
        clf.fit(X_train, y_mapped)
        fit_s = time.perf_counter() - t0
        clf.submit_predict(X_test, output_type="probas")
        clf.save_model(ckpt)

    t_pred = time.perf_counter()
    proba_small = clf.wait_for_predict()
    pred_s = time.perf_counter() - t_pred
    timings = getattr(clf, "last_predict_timings", None) or {}
    if isinstance(timings, dict) and "predict_s" in timings:
        pred_s = float(timings["predict_s"])

    orig_classes = present[np.asarray(clf.classes_, dtype=np.int32)]
    proba = np.zeros((len(X_test), n_classes), dtype=np.float32)
    proba[:, orig_classes] = proba_small
    return proba, fit_s, pred_s, f"Prior Labs Hosted API ({model_path})"


def score_run(y_test, proba, class_names, in_uniform, train_counts):
    y_pred = np.argmax(proba, axis=1)
    labels = list(range(len(class_names)))
    rec = recall_score(y_test, y_pred, labels=labels, average=None, zero_division=0.0)
    f1 = f1_score(y_test, y_pred, labels=labels, average=None, zero_division=0.0)
    per_class_rec = {class_names[i]: float(rec[i]) for i in labels}
    per_class_f1 = {class_names[i]: float(f1[i]) for i in labels}

    return {
        "uniform_accuracy": float(accuracy_score(y_test[in_uniform], y_pred[in_uniform])),
        "macro_f1": float(f1_score(y_test, y_pred, labels=labels, average="macro", zero_division=0.0)),
        "rare_macro_recall": float(np.mean([per_class_rec[c] for c in RARE_ATTACKS])),
        "rare_macro_f1": float(np.mean([per_class_f1[c] for c in RARE_ATTACKS])),
        "per_class_recall": per_class_rec,
        "per_class_f1": per_class_f1,
        "train_class_counts": train_counts,
    }


def save_results(results):
    RESULTS_DIR.mkdir(exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(results, indent=2))
    rows = [
        {
            "model": r["model"],
            "n_train": r["n_train"],
            "n_test": r["n_test"],
            "n_features": r["n_features"],
            "uniform_accuracy": round(r["metrics"]["uniform_accuracy"], 4),
            "macro_f1": round(r["metrics"]["macro_f1"], 4),
            "rare_macro_recall": round(r["metrics"]["rare_macro_recall"], 4),
            "fit_time_s": round(r["fit_time_s"], 2),
            "predict_time_s": round(r["predict_time_s"], 2),
            "total_time_s": round(r["total_time_s"], 2),
            "hardware": r["hardware"],
        }
        for r in results
    ]
    pd.DataFrame(rows).sort_values(["n_train", "model"]).to_csv(SUMMARY_CSV, index=False)


def estimate_costs(meta):
    tabpfn_client = init_tabpfn()
    print(tabpfn_client.get_api_usage())
    n_feat, n_test = len(meta["features"]), meta["test_rows"]
    X_te = np.broadcast_to(np.zeros((1, 1), dtype=np.int8), (n_test, n_feat))
    for model_name, n_train in EXPERIMENT_PLAN:
        if not model_name.startswith("tabpfn"):
            continue
        ver = "v4" if model_name == "tabpfn_4" else "v3.5"
        X_tr = np.broadcast_to(np.zeros((1, 1), dtype=np.int8), (n_train, n_feat))
        est = tabpfn_client.estimate_cost(X_tr, X_te, model_version=ver, operation="predict")
        print(f"  {model_name:10s} @ {n_train:>10,} rows -> {est.estimated_cost:,} tokens")


def main():
    parser = argparse.ArgumentParser(description="Reproduce CSE-CIC-IDS2018 TabPFN-4 benchmark.")
    parser.add_argument("--estimate-cost", action="store_true", help="Print API token costs without running.")
    parser.add_argument("--fresh", action="store_true", help="Ignore saved results and re-run everything.")
    args = parser.parse_args()

    download_all()
    meta = prepare_splits()

    if args.estimate_cost:
        estimate_costs(meta)
        return

    X_test, y_test, in_uniform = load_test(meta)
    results = [] if args.fresh or not RESULTS_JSON.exists() else json.loads(RESULTS_JSON.read_text())
    done = {(r["model"], int(r["n_train"])) for r in results}

    for n_train in sorted({n for _, n in EXPERIMENT_PLAN}):
        todo = [m for m, n in EXPERIMENT_PLAN if n == n_train and (m, n) not in done]
        if not todo:
            print(f"Already completed all models at {n_train:,} rows; skipping.")
            continue

        X_train, y_train, train_counts = load_train_slice(meta, n_train)
        for model_name in todo:
            print(f"Running {model_name} on {n_train:,} rows...")
            proba, fit_s, pred_s, hw = run_model(model_name, X_train, y_train, X_test, len(meta["class_names"]))
            metrics = score_run(y_test, proba, meta["class_names"], in_uniform, train_counts)
            results.append({
                "model": model_name,
                "n_train": n_train,
                "n_test": len(X_test),
                "n_features": X_test.shape[1],
                "fit_time_s": fit_s,
                "predict_time_s": pred_s,
                "total_time_s": fit_s + pred_s,
                "hardware": hw,
                "metrics": metrics,
            })
            save_results(results)
            print(f"  -> Acc={metrics['uniform_accuracy']:.4f} | Macro-F1={metrics['macro_f1']:.4f} | Rare-Recall={metrics['rare_macro_recall']:.4f} | Time={fit_s + pred_s:.1f}s")

        del X_train, y_train
        gc.collect()

    make_plots()
    print("\nSummary:")
    print(pd.read_csv(SUMMARY_CSV).to_string(index=False))


if __name__ == "__main__":
    main()
