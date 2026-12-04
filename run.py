#!/usr/bin/env python3
"""One-command CLI for Advent of TabPFN-4 Day 1: Rare Cyberattack Detection at 10M-Row Scale."""

from __future__ import annotations

import argparse
import gc
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import DEFAULT_SCALES, RARE_ATTACK_CLASSES, RESULTS_DIR
from src.cost import run_cost_estimation
from src.data import download_dataset, load_metadata, load_test_set, load_train_slice, prepare_dataset
from src.metrics import evaluate_predictions
from src.models import ALL_MODELS, LOCAL_MODELS, MODEL_MAX_ROWS, fit_and_predict
from src.plots import generate_all_plots


def _parse_scales(raw: str | None) -> tuple[int, ...]:
    if not raw:
        return DEFAULT_SCALES
    return tuple(sorted(int(x.strip().replace("_", "")) for x in raw.split(",") if x.strip()))


def _parse_models(raw: str | None) -> list[str]:
    if not raw:
        return list(LOCAL_MODELS)
    if raw.strip().lower() == "all":
        return list(ALL_MODELS)
    if raw.strip().lower() == "local":
        return list(LOCAL_MODELS)
    models = [m.strip() for m in raw.split(",") if m.strip()]
    for m in models:
        if m not in ALL_MODELS:
            raise ValueError(f"Unknown model '{m}'. Valid options: {', '.join(ALL_MODELS)}")
    return models


def _results_file() -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR / "benchmark_results.json"


def _load_existing_results() -> list[dict[str, Any]]:
    path = _results_file()
    if path.exists():
        with path.open() as f:
            return json.load(f)
    return []


def _save_results(results: list[dict[str, Any]]) -> None:
    path = _results_file()
    with path.open("w") as f:
        json.dump(results, f, indent=2)

    # Also emit flat CSV summary for quick inspection / spreadsheets
    flat = []
    for r in results:
        m = r["metrics"]
        flat.append(
            {
                "model": r["model"],
                "n_train": r["n_train"],
                "n_test": r["n_test"],
                "n_features": r["n_features"],
                "macro_f1": round(m["macro_f1"], 4),
                "rare_macro_recall": round(m["rare_macro_recall"], 4),
                "rare_macro_f1": round(m["rare_macro_f1"], 4),
                "rare_detected_ge50pct": m["rare_classes_detected_ge50pct"],
                "rare_blind_lt5pct": m["rare_classes_blind_lt5pct"],
                "binary_pr_auc_uniform": round(m["binary_pr_auc_uniform"], 4),
                "binary_recall_at_0.1pct_fpr": round(m["binary_recall_at_0.1pct_fpr"], 4),
                "uniform_accuracy": round(m["uniform_accuracy"], 4),
                "fit_time_s": round(r["fit_time_s"], 2),
                "predict_time_s": round(r["predict_time_s"], 2),
                "total_time_s": round(r["total_time_s"], 2),
                "hardware": r["hardware"],
                "estimated_tokens": r.get("extra", {}).get("estimated_tokens", ""),
            }
        )
    pd.DataFrame(flat).sort_values(["model", "n_train"]).to_csv(
        RESULTS_DIR / "summary.csv", index=False
    )


def cmd_download(args: argparse.Namespace) -> None:
    download_dataset(include_tuesday=not args.fast_9days, force=args.force)


def cmd_prepare(args: argparse.Namespace) -> None:
    meta = prepare_dataset(include_tuesday=not args.fast_9days, force=args.force)
    print("\nClass counts across nested uniform training slices:")
    scales_avail = list(meta["scale_class_counts"].keys())
    header = "| Class | Test Support | " + " | ".join(f"{int(s):,}" for s in scales_avail) + " |"
    sep = "|---|---:|" + "|".join("---:" for _ in scales_avail) + "|"
    print(header)
    print(sep)
    for cls in meta["class_names"]:
        mark = "★ " if cls in RARE_ATTACK_CLASSES else ""
        row = f"| {mark}{cls} | {meta['test_class_counts'][cls]:,} | " + " | ".join(
            f"{meta['scale_class_counts'][s][cls]:,}" for s in scales_avail
        ) + " |"
        print(row)


def cmd_estimate_cost(args: argparse.Namespace) -> None:
    meta = load_metadata()
    scales = _parse_scales(args.scales)
    scales = tuple(s for s in scales if s <= meta["train_pool_rows"])
    payload = run_cost_estimation(
        n_features=len(meta["features"]),
        n_test=meta["test_rows"],
        scales=scales,
        include_v35=not args.v4_only,
        n_estimators=args.n_estimators,
    )
    print("\n=== Prior Labs API Usage ===")
    print(payload["usage_summary"])
    print("\n=== Dry-Run Token Cost Estimates (0 tokens spent) ===")
    print("| Model | Train Rows | Test Rows | Features | Estimators | Est. Tokens |")
    print("|---|---:|---:|---:|---:|---:|")
    for r in payload["estimates"]:
        print(
            f"| TabPFN-{r['model_version']} | {r['n_train']:,} | {r['n_test']:,} | "
            f"{r['n_features']} | {r['n_estimators']} | {r['estimated_tokens']:,} |"
        )
    t = payload["totals"]
    print(
        f"\nTotals -> TabPFN-4: {t['v4_tokens']:,} tokens | "
        f"TabPFN-3.5: {t['v3_5_tokens']:,} tokens | Combined: {t['combined_tokens']:,} tokens"
    )
    print(f"Saved to {RESULTS_DIR / 'cost_estimates.json'}")


def cmd_benchmark(args: argparse.Namespace) -> None:
    meta = load_metadata()
    scales = _parse_scales(args.scales)
    models = _parse_models(args.models)
    class_names: list[str] = meta["class_names"]

    X_test, y_test, in_uniform = load_test_set(meta)
    print(
        f"[benchmark] Loaded fixed test set: {len(X_test):,} rows "
        f"({int(in_uniform.sum()):,} uniform SOC slice), {X_test.shape[1]} features, "
        f"{len(class_names)} classes."
    )

    results = _load_existing_results() if args.resume else []
    done_keys = {(r["model"], int(r["n_train"])) for r in results}

    for n_train in scales:
        if n_train > meta["train_pool_rows"]:
            print(
                f"[benchmark] Skipping n_train={n_train:,} (exceeds train_pool_rows={meta['train_pool_rows']:,})."
            )
            continue

        pending_models = [
            m
            for m in models
            if n_train <= MODEL_MAX_ROWS[m]
            and (args.overwrite or (m, n_train) not in done_keys)
        ]
        if not pending_models:
            print(f"[benchmark] All requested models already completed for n_train={n_train:,}; skipping.")
            continue

        print(f"\n[benchmark] Loading nested train slice n_train={n_train:,}...")
        X_train, y_train, train_class_counts = load_train_slice(meta, n_train)
        rare_summary = ", ".join(
            f"{c}={train_class_counts.get(c, 0)}" for c in RARE_ATTACK_CLASSES
        )
        print(f"            Rare class counts in slice: {rare_summary}")

        for model_name in pending_models:
            print(f"[benchmark] Running {model_name} on n_train={n_train:,}...")
            out = fit_and_predict(
                model_name=model_name,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                n_total_classes=len(class_names),
                n_estimators_tabpfn=args.n_estimators,
            )
            metrics = evaluate_predictions(
                y_true=y_test,
                y_pred=out.y_pred,
                y_proba=out.y_proba,
                class_names=class_names,
                in_uniform_test=in_uniform,
                train_class_counts=train_class_counts,
            )

            entry = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "model": model_name,
                "n_train": int(n_train),
                "n_test": int(len(X_test)),
                "n_features": int(X_test.shape[1]),
                "fit_time_s": float(out.fit_time_s),
                "predict_time_s": float(out.predict_time_s),
                "total_time_s": float(out.total_time_s),
                "hardware": out.hardware,
                "extra": out.extra,
                "metrics": metrics,
            }

            # Replace existing entry if --overwrite, else append
            results = [
                r for r in results if not (r["model"] == model_name and int(r["n_train"]) == n_train)
            ]
            results.append(entry)
            done_keys.add((model_name, n_train))
            _save_results(results)

            print(
                f"            -> Macro-F1={metrics['macro_f1']:.4f} | "
                f"Rare-Recall={metrics['rare_macro_recall']:.4f} "
                f"(detected>=50%: {metrics['rare_classes_detected_ge50pct']}/{len(RARE_ATTACK_CLASSES)}, "
                f"blind<5%: {metrics['rare_classes_blind_lt5pct']}) | "
                f"BinRecall@0.1%FPR={metrics['binary_recall_at_0.1pct_fpr']:.4f} | "
                f"Time={out.total_time_s:.1f}s"
            )

        del X_train, y_train
        gc.collect()


def cmd_plot(args: argparse.Namespace) -> None:
    paths = generate_all_plots()
    print("[plot] Generated figures:")
    for name, path in paths.items():
        print(f"  - {name}: {path}")


def cmd_report(args: argparse.Namespace) -> None:
    summary_csv = RESULTS_DIR / "summary.csv"
    if not summary_csv.exists():
        raise FileNotFoundError(f"No summary CSV found at {summary_csv}. Run benchmark first.")
    df = pd.read_csv(summary_csv)
    print("\n### Benchmark Summary Table\n")
    print(df.to_markdown(index=False))

    results = _load_existing_results()
    print("\n### Ultra-Rare Attack Recall Breakdown\n")
    cols = ["model", "n_train"] + list(RARE_ATTACK_CLASSES)
    rows = []
    for r in sorted(results, key=lambda x: (x["model"], x["n_train"])):
        rec = r["metrics"]["per_class_recall"]
        cnt = r["metrics"]["train_class_counts"]
        row = {"model": r["model"], "n_train": f"{r['n_train']:,}"}
        for c in RARE_ATTACK_CLASSES:
            row[c] = f"{rec.get(c, 0.0)*100:.1f}% (n={cnt.get(c, 0)})"
        rows.append(row)
    print(pd.DataFrame(rows)[cols].to_markdown(index=False))


def cmd_all(args: argparse.Namespace) -> None:
    cmd_download(args)
    cmd_prepare(args)
    cmd_benchmark(args)
    cmd_plot(args)
    cmd_report(args)


def cmd_reproduce(args: argparse.Namespace) -> None:
    """Reproduce the exact published benchmark (100k/500k/10M TabPFN-4 + 100k/500k TabPFN-3.5 & XGBoost)."""
    dl_args = argparse.Namespace(fast_9days=False, force=args.force)
    cmd_download(dl_args)
    cmd_prepare(dl_args)

    for models, scales in (
        ("tabpfn_4", "100000,500000,10000000"),
        ("tabpfn_3_5,xgboost_tuned", "100000,500000"),
    ):
        bm_args = argparse.Namespace(
            models=models,
            scales=scales,
            n_estimators=None,
            resume=args.resume,
            overwrite=args.overwrite,
        )
        cmd_benchmark(bm_args)

    cmd_plot(args)
    cmd_report(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Advent of TabPFN-4 Day 1 — Rare Cyberattack Detection on CSE-CIC-IDS2018 (up to 10M rows)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download", help="Download CSE-CIC-IDS2018 CSVs from public AWS Open Data S3.")
    p_dl.add_argument("--fast-9days", action="store_true", help="Skip 4 GB Tuesday file (~8.3M rows instead of 16.2M).")
    p_dl.add_argument("--force", action="store_true", help="Re-download existing files.")
    p_dl.set_defaults(func=cmd_download)

    p_prep = sub.add_parser("prepare", help="Clean CSVs via DuckDB and build deterministic nested Parquet splits.")
    p_prep.add_argument("--fast-9days", action="store_true", help="Prepare 9 core days (~6.6M train pool) instead of 10 days (10M).")
    p_prep.add_argument("--force", action="store_true", help="Recompute cleaned Parquets and splits.")
    p_prep.set_defaults(func=cmd_prepare)

    p_cost = sub.add_parser("estimate-cost", help="Dry-run TabPFN-4 & TabPFN-3.5 API token cost (spends 0 tokens).")
    p_cost.add_argument("--scales", type=str, default=None, help="Comma-separated train row counts.")
    p_cost.add_argument("--v4-only", action="store_true", help="Only estimate TabPFN-4.")
    p_cost.add_argument("--n-estimators", type=int, default=None, help="Optional TabPFN n_estimators override.")
    p_cost.set_defaults(func=cmd_estimate_cost)

    p_bm = sub.add_parser("benchmark", help="Run scaling benchmarks and append/save results incrementally.")
    p_bm.add_argument(
        "--models",
        type=str,
        default="local",
        help=f"Comma-separated models or 'local'/'all'. Choices: {', '.join(ALL_MODELS)}",
    )
    p_bm.add_argument("--scales", type=str, default=None, help="Comma-separated train row counts (e.g. 50000,100000,500000,1000000,5000000,10000000).")
    p_bm.add_argument("--n-estimators", type=int, default=None, help="Optional TabPFN n_estimators override.")
    p_bm.add_argument("--no-resume", dest="resume", action="store_false", default=True, help="Start fresh results file.")
    p_bm.add_argument("--overwrite", action="store_true", help="Re-run (model, n_train) pairs already in results.")
    p_bm.set_defaults(func=cmd_benchmark)

    p_plot = sub.add_parser("plot", help="Generate all publication-quality plots in results/plots/.")
    p_plot.set_defaults(func=cmd_plot)

    p_rep = sub.add_parser("report", help="Print Markdown summary and rare-attack recall tables.")
    p_rep.set_defaults(func=cmd_report)

    p_rep_all = sub.add_parser(
        "reproduce",
        help="One command to download, prepare, run the exact published 100k/500k/10M matrix, plot, and report.",
    )
    p_rep_all.add_argument("--force", action="store_true")
    p_rep_all.add_argument("--no-resume", dest="resume", action="store_false", default=True)
    p_rep_all.add_argument("--overwrite", action="store_true")
    p_rep_all.set_defaults(func=cmd_reproduce)

    p_all = sub.add_parser("all", help="Run download -> prepare -> benchmark -> plot -> report end-to-end.")
    p_all.add_argument("--fast-9days", action="store_true")
    p_all.add_argument("--force", action="store_true")
    p_all.add_argument("--models", type=str, default="local")
    p_all.add_argument("--scales", type=str, default=None)
    p_all.add_argument("--n-estimators", type=int, default=None)
    p_all.add_argument("--no-resume", dest="resume", action="store_false", default=True)
    p_all.add_argument("--overwrite", action="store_true")
    p_all.set_defaults(func=cmd_all)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
