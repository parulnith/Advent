"""Publication-quality plots for Advent of TabPFN-4 Day 1 (CSE-CIC-IDS2018)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import BENIGN_LABEL, PLOTS_DIR, RARE_ATTACK_CLASSES, RESULTS_DIR

MODEL_STYLES: dict[str, dict[str, str]] = {
    "tabpfn_4": {"label": "TabPFN-4 (default)", "color": "#2563eb", "marker": "o", "ls": "-"},
    "tabpfn_4_weighted": {
        "label": "TabPFN-4 (sample_weight)",
        "color": "#7c3aed",
        "marker": "D",
        "ls": "--",
    },
    "tabpfn_3_5": {"label": "TabPFN-3.5 (default)", "color": "#0891b2", "marker": "s", "ls": "-."},
    "xgboost_default": {"label": "XGBoost (default)", "color": "#d97706", "marker": "^", "ls": "-"},
    "xgboost_tuned": {"label": "XGBoost (tuned)", "color": "#dc2626", "marker": "v", "ls": "--"},
    "lightgbm_default": {"label": "LightGBM (default)", "color": "#16a34a", "marker": "P", "ls": ":"},
}


def _fmt_rows(n: int) -> str:
    if n >= 1_000_000:
        val = n / 1_000_000
        return f"{val:g}M"
    if n >= 1_000:
        val = n / 1_000
        return f"{val:g}k"
    return str(n)


def load_results(results_path: Path | None = None) -> list[dict]:
    path = results_path or (RESULTS_DIR / "benchmark_results.json")
    if not path.exists():
        raise FileNotFoundError(f"No benchmark results found at {path}")
    with path.open() as f:
        return json.load(f)


def plot_scaling_and_speed(results: list[dict], out_path: Path) -> None:
    """Two-panel hero figure: (A) Macro-F1 & Rare-Attack Recall vs. Rows, (B) Wall-Clock Time."""
    sns.set_theme(style="whitegrid", font_scale=1.05)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), dpi=180)

    df = pd.DataFrame(
        [
            {
                "model": r["model"],
                "n_train": r["n_train"],
                "macro_f1": r["metrics"]["macro_f1"],
                "rare_macro_recall": r["metrics"]["rare_macro_recall"],
                "total_time_s": r["total_time_s"],
            }
            for r in results
        ]
    ).sort_values(["model", "n_train"])

    all_sizes = sorted(df["n_train"].unique())
    x_labels = [_fmt_rows(s) for s in all_sizes]

    panels = [
        ("macro_f1", "A. Multiclass Macro-F1 (All Attack Classes)", "Macro-F1"),
        ("rare_macro_recall", "B. Ultra-Rare Attack Recall (5 Rarest Classes)", "Mean Recall"),
        ("total_time_s", "C. End-to-End Fit + Predict Wall Time", "Seconds (log scale)"),
    ]

    for ax, (col, title, ylabel) in zip(axes, panels):
        for model_key, grp in df.groupby("model"):
            style = MODEL_STYLES.get(
                model_key, {"label": model_key, "color": "#4b5563", "marker": "o", "ls": "-"}
            )
            ax.plot(
                grp["n_train"],
                grp[col],
                label=style["label"],
                color=style["color"],
                marker=style["marker"],
                linestyle=style["ls"],
                linewidth=2.3,
                markersize=7,
            )
        ax.set_xscale("log")
        if col == "total_time_s":
            ax.set_yscale("log")
        else:
            ax.set_ylim(-0.02, 1.05)
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xticks(all_sizes)
        ax.set_xticklabels(x_labels)
        ax.set_xlabel("Training Context Size (Uniform Realistic Traffic Stream)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold", pad=10)
        ax.grid(True, which="major", alpha=0.35)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=min(len(labels), 6),
        frameon=True,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle(
        f"CSE-CIC-IDS2018: What Scaling from {_fmt_rows(all_sizes[0])} to {_fmt_rows(all_sizes[-1])} Network Flows Buys You",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout(rect=[0, 0.06, 1, 0.98])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_rare_attacks_bar(
    results: list[dict],
    out_path: Path,
    preferred_models: tuple[str, ...] = (
        "tabpfn_4",
        "tabpfn_4_weighted",
        "xgboost_tuned",
        "xgboost_default",
    ),
) -> str:
    """Simple, easy-to-read bar chart showing how rare-attack detection jumps with more rows."""
    available_models = {r["model"] for r in results}
    chosen_model = next((m for m in preferred_models if m in available_models), None)
    if chosen_model is None:
        chosen_model = next(iter(available_models))

    model_runs = sorted(
        [r for r in results if r["model"] == chosen_model], key=lambda r: r["n_train"]
    )
    focus_classes = ["SQL Injection", "Brute Force -XSS", "Brute Force -Web"]

    rows = []
    for run in model_runs:
        size_label = f"{_fmt_rows(run['n_train'])} rows"
        rec = run["metrics"]["per_class_recall"]
        cnt = run["metrics"]["train_class_counts"]
        for cls in focus_classes:
            if cls in rec:
                rows.append(
                    {
                        "Attack": cls,
                        "Training Size": size_label,
                        "Caught (%)": rec[cls] * 100.0,
                        "n": cnt.get(cls, 0),
                    }
                )

    plot_df = pd.DataFrame(rows)
    sns.set_theme(style="whitegrid", font_scale=1.05)
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=180)
    palette = ["#ef4444", "#f59e0b", "#16a34a"][: len(model_runs)]
    sns.barplot(
        data=plot_df,
        x="Attack",
        y="Caught (%)",
        hue="Training Size",
        palette=palette,
        ax=ax,
    )
    ax.set_ylim(0, 118)
    ax.set_ylabel("Attacks Caught on Held-Out Test Set (%)")
    ax.set_xlabel("")
    model_title = MODEL_STYLES.get(chosen_model, {"label": chosen_model})["label"]
    ax.set_title(
        f"Rare Web & Injection Attacks Caught by {model_title} as Data Scales",
        fontsize=12.5,
        fontweight="bold",
        pad=26,
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=len(model_runs), frameon=True, title=None)

    # Annotate each bar with % caught and training count n
    hue_levels = [f"{_fmt_rows(r['n_train'])} rows" for r in model_runs]
    for h_idx, container in enumerate(ax.containers):
        size_lbl = hue_levels[h_idx]
        sub = plot_df[plot_df["Training Size"] == size_lbl]
        labels = [f"{row['Caught (%)']:.0f}%\n(n={row['n']})" for _, row in sub.iterrows()]
        ax.bar_label(container, labels=labels, fontsize=8.5, padding=3)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return chosen_model


def plot_model_comparison_at_max_scale(results: list[dict], out_path: Path) -> None:
    """Side-by-side comparison of each model at its largest evaluated training slice."""
    by_model: dict[str, dict] = {}
    for r in results:
        m = r["model"]
        if m not in by_model or r["n_train"] > by_model[m]["n_train"]:
            by_model[m] = r

    rows = []
    for m, r in by_model.items():
        label = f"{MODEL_STYLES.get(m, {'label': m})['label']}\n({_fmt_rows(r['n_train'])})"
        rows.append(
            {
                "Model": label,
                "Accuracy": r["metrics"]["uniform_accuracy"],
                "Macro-F1 (15 classes)": r["metrics"]["macro_f1"],
                "Avg Rare-Attack Recall": r["metrics"]["rare_macro_recall"],
            }
        )

    plot_df = pd.DataFrame(rows).melt(id_vars="Model", var_name="Metric", value_name="Score")
    sns.set_theme(style="whitegrid", font_scale=1.0)
    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=180)
    sns.barplot(data=plot_df, x="Model", y="Score", hue="Metric", palette="viridis", ax=ax)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    ax.set_title("Best-Scale Comparison Across Models (Held-Out CSE-CIC-IDS2018)", fontweight="bold", pad=28)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=3, frameon=True, title=None)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8.5, padding=2)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_all_plots(results_path: Path | None = None) -> dict[str, Path]:
    results = load_results(results_path)
    out: dict[str, Path] = {}

    p1 = PLOTS_DIR / "01_scaling_and_speed.png"
    plot_scaling_and_speed(results, p1)
    out["scaling_and_speed"] = p1

    p2 = PLOTS_DIR / "02_rare_attacks_by_scale.png"
    plot_rare_attacks_bar(results, p2)
    out["rare_attacks_by_scale"] = p2

    p3 = PLOTS_DIR / "03_model_comparison_best_scale.png"
    plot_model_comparison_at_max_scale(results, p3)
    out["model_comparison"] = p3

    return out
