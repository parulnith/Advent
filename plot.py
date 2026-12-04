"""Generate the 3 benchmark plots from results/benchmark_results.json."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

RESULTS_PATH = Path("results/benchmark_results.json")
PLOTS_DIR = Path("results/plots")

STYLES = {
    "tabpfn_4": ("TabPFN-4 (default)", "#2563eb", "o", "-"),
    "tabpfn_3_5": ("TabPFN-3.5 (default)", "#0891b2", "s", "-."),
    "xgboost_tuned": ("XGBoost (tuned)", "#dc2626", "v", "--"),
}


def fmt_rows(n):
    return f"{n / 1_000_000:g}M" if n >= 1_000_000 else f"{n / 1_000:g}k"


def make_plots():
    results = json.loads(RESULTS_PATH.read_text())
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame([
        {
            "model": r["model"],
            "n_train": r["n_train"],
            "accuracy": r["metrics"]["uniform_accuracy"],
            "macro_f1": r["metrics"]["macro_f1"],
            "rare_recall": r["metrics"]["rare_macro_recall"],
            "total_time_s": r["total_time_s"],
        }
        for r in results
    ]).sort_values(["model", "n_train"])

    # 1. Scaling quality and wall-clock time
    sns.set_theme(style="whitegrid", font_scale=1.05)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), dpi=180)
    sizes = sorted(df["n_train"].unique())
    ticks = [fmt_rows(s) for s in sizes]

    panels = [
        ("macro_f1", "A. Macro-F1 (15 Classes)", "Macro-F1"),
        ("rare_recall", "B. Avg Recall on 5 Rarest Attacks", "Mean Recall"),
        ("total_time_s", "C. Fit + Predict Wall Time", "Seconds (log scale)"),
    ]
    for ax, (col, title, ylabel) in zip(axes, panels):
        for model, grp in df.groupby("model"):
            label, color, marker, ls = STYLES.get(model, (model, "#4b5563", "o", "-"))
            ax.plot(grp["n_train"], grp[col], label=label, color=color, marker=marker, ls=ls, lw=2.3, ms=7)
        ax.set_xscale("log")
        ax.set_yscale("log") if col == "total_time_s" else ax.set_ylim(-0.02, 1.05)
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xticks(sizes)
        ax.set_xticklabels(ticks)
        ax.set_xlabel("Training rows")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"CSE-CIC-IDS2018: Scaling from {ticks[0]} to {ticks[-1]} Network Flows", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout(rect=[0, 0.06, 1, 0.98])
    fig.savefig(PLOTS_DIR / "01_scaling_and_speed.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Simple bar chart for the 3 rarest web/injection attacks (TabPFN-4)
    v4_runs = sorted([r for r in results if r["model"] == "tabpfn_4"], key=lambda r: r["n_train"])
    focus = ["SQL Injection", "Brute Force -XSS", "Brute Force -Web"]
    bar_rows = []
    for run in v4_runs:
        for cls in focus:
            bar_rows.append({
                "Attack": cls,
                "Training Size": f"{fmt_rows(run['n_train'])} rows",
                "Caught (%)": run["metrics"]["per_class_recall"][cls] * 100.0,
                "n": run["metrics"]["train_class_counts"][cls],
            })
    bar_df = pd.DataFrame(bar_rows)

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=180)
    sns.barplot(data=bar_df, x="Attack", y="Caught (%)", hue="Training Size", palette=["#ef4444", "#f59e0b", "#16a34a"], ax=ax)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Attacks Caught on Held-Out Test Set (%)")
    ax.set_xlabel("")
    ax.set_title("Rare Web & Injection Attacks Caught by TabPFN-4 (default) as Data Scales", fontsize=12.5, fontweight="bold", pad=26)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=len(v4_runs), frameon=True, title=None)
    for i, container in enumerate(ax.containers):
        lbl = f"{fmt_rows(v4_runs[i]['n_train'])} rows"
        sub = bar_df[bar_df["Training Size"] == lbl]
        ax.bar_label(container, labels=[f"{r['Caught (%)']:.0f}%\n(n={r['n']})" for _, r in sub.iterrows()], fontsize=8.5, padding=3)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "02_rare_attacks_by_scale.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Best-scale model comparison (Macro-F1 & Rare-Attack Recall; Accuracy stays in summary table)
    order = ["xgboost_tuned", "tabpfn_3_5", "tabpfn_4"]
    best_by_model = {m: grp.iloc[-1] for m, grp in df.groupby("model")}
    comp_rows = [
        {
            "Model": f"{STYLES[m][0]}\n({fmt_rows(int(best_by_model[m]['n_train']))})",
            "Macro-F1 (15 classes)": best_by_model[m]["macro_f1"],
            "Avg Rare-Attack Recall": best_by_model[m]["rare_recall"],
        }
        for m in order
        if m in best_by_model
    ]
    comp_df = pd.DataFrame(comp_rows).melt(id_vars="Model", var_name="Metric", value_name="Score")
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=180)
    sns.barplot(data=comp_df, x="Model", y="Score", hue="Metric", palette=["#2563eb", "#16a34a"], ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("")
    ax.set_title("Best-Scale Comparison: Macro-F1 & Rare-Attack Recall", fontweight="bold", pad=26)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=2, frameon=True, title=None)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=9.5, padding=3)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "03_model_comparison_best_scale.png", bbox_inches="tight")
    plt.close(fig)

    print("Saved 3 plots to results/plots/")


if __name__ == "__main__":
    make_plots()
