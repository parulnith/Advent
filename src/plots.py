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


def plot_rare_attack_heatmap(
    results: list[dict],
    out_path: Path,
    preferred_models: tuple[str, ...] = (
        "tabpfn_4",
        "tabpfn_4_weighted",
        "xgboost_tuned",
        "xgboost_default",
        "lightgbm_default",
    ),
) -> str:
    """Killer visual: Per-attack-class recall heatmap sorted from rarest to most common."""
    available_models = {r["model"] for r in results}
    chosen_model = next((m for m in preferred_models if m in available_models), None)
    if chosen_model is None:
        chosen_model = next(iter(available_models))

    model_runs = sorted(
        [r for r in results if r["model"] == chosen_model], key=lambda r: r["n_train"]
    )
    largest = model_runs[-1]
    counts = largest["metrics"]["train_class_counts"]

    # Sort classes from rarest to most common (keeping Benign at the bottom)
    attack_classes = sorted(
        [c for c in counts.keys() if c != BENIGN_LABEL],
        key=lambda c: counts[c],
    )
    ordered_classes = attack_classes + ([BENIGN_LABEL] if BENIGN_LABEL in counts else [])

    col_labels = [_fmt_rows(r["n_train"]) for r in model_runs]
    matrix = np.zeros((len(ordered_classes), len(model_runs)), dtype=float)
    annot = np.empty((len(ordered_classes), len(model_runs)), dtype=object)

    for j, run in enumerate(model_runs):
        rec = run["metrics"]["per_class_recall"]
        tr_cnt = run["metrics"]["train_class_counts"]
        for i, cls in enumerate(ordered_classes):
            val = rec.get(cls, 0.0)
            cnt = tr_cnt.get(cls, 0)
            matrix[i, j] = val * 100.0
            annot[i, j] = f"{val * 100:.0f}%\n(n={cnt:,})"

    row_labels = [
        f"★ {c}" if c in RARE_ATTACK_CLASSES else c for c in ordered_classes
    ]

    sns.set_theme(style="white", font_scale=0.95)
    fig, ax = plt.subplots(figsize=(max(9, 1.9 * len(model_runs) + 3.5), 0.62 * len(ordered_classes) + 2.2), dpi=180)
    sns.heatmap(
        matrix,
        annot=annot,
        fmt="",
        cmap="RdYlGn",
        vmin=0,
        vmax=100,
        linewidths=0.6,
        linecolor="#e5e7eb",
        xticklabels=col_labels,
        yticklabels=row_labels,
        cbar_kws={"label": "Held-Out Recall (%)"},
        ax=ax,
    )
    model_title = MODEL_STYLES.get(chosen_model, {"label": chosen_model})["label"]
    ax.set_xlabel("Training Context Size (Uniform Stream) — cell shows Recall % & train count (n)", fontweight="bold")
    ax.set_ylabel("Traffic Class (sorted rarest → commonest; ★ = ultra-rare)", fontweight="bold")
    ax.set_title(
        f"Per-Attack Recall Heatmap ({model_title}): Blind at 100k → Detected at Scale",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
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
                "Macro-F1": r["metrics"]["macro_f1"],
                "Rare-Attack Recall": r["metrics"]["rare_macro_recall"],
                "Binary Recall @ 0.1% FPR": r["metrics"]["binary_recall_at_0.1pct_fpr"],
            }
        )

    plot_df = pd.DataFrame(rows).melt(id_vars="Model", var_name="Metric", value_name="Score")
    sns.set_theme(style="whitegrid", font_scale=1.0)
    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=180)
    sns.barplot(data=plot_df, x="Model", y="Score", hue="Metric", palette="viridis", ax=ax)
    ax.set_ylim(0, 1.12)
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

    p2 = PLOTS_DIR / "02_rare_attack_heatmap.png"
    plot_rare_attack_heatmap(results, p2)
    out["rare_attack_heatmap"] = p2

    p3 = PLOTS_DIR / "03_model_comparison_best_scale.png"
    plot_model_comparison_at_max_scale(results, p3)
    out["model_comparison"] = p3

    return out
