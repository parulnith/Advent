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
            "accuracy": r["metrics"]["uniform_accuracy"] * 100.0,
            "rare_caught_pct": r["metrics"]["rare_macro_recall"] * 100.0,
            "total_time_s": r["total_time_s"],
        }
        for r in results
    ]).sort_values(["model", "n_train"])

    # 1. Scaling rare-attack detection and wall-clock time
    sns.set_theme(style="whitegrid", font_scale=1.05)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=180)
    sizes = sorted(df["n_train"].unique())
    ticks = [fmt_rows(s) for s in sizes]

    panels = [
        ("rare_caught_pct", "A. Rare Attacks Caught (avg across 5 rarest)", "Caught (%)"),
        ("total_time_s", "B. Reported Fit + Predict Time", "Seconds (log scale)"),
    ]
    for ax, (col, title, ylabel) in zip(axes, panels):
        for model, grp in df.groupby("model"):
            label, color, marker, ls = STYLES.get(model, (model, "#4b5563", "o", "-"))
            ax.plot(grp["n_train"], grp[col], label=label, color=color, marker=marker, ls=ls, lw=2.3, ms=7)
        ax.set_xscale("log")
        ax.set_yscale("log") if col == "total_time_s" else ax.set_ylim(0, 100)
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xticks(sizes)
        ax.set_xticklabels(ticks)
        ax.set_xlabel("Training rows")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=True, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(f"CSE-CIC-IDS2018: Scaling from {ticks[0]} to {ticks[-1]} Network Flows", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout(rect=[0, 0.06, 1, 0.98])
    fig.savefig(PLOTS_DIR / "01_scaling_and_speed.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Bar chart for the 3 rarest web/injection attacks (TabPFN-4)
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
    ax.set_ylabel("Attacks Caught on Test Set (%)")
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

    # 3. Head-to-head at 500k + TabPFN-4 scaled to 10M
    picks = [
        ("xgboost_tuned", 500_000, "#dc2626"),
        ("tabpfn_3_5", 500_000, "#0891b2"),
        ("tabpfn_4", 500_000, "#60a5fa"),
        ("tabpfn_4", 10_000_000, "#2563eb"),
    ]
    rows_comp, colors_comp = [], []
    for m, n, col in picks:
        sub = df[(df["model"] == m) & (df["n_train"] == n)]
        if not sub.empty:
            rows_comp.append({
                "Model": f"{STYLES[m][0]}\n({fmt_rows(n)} rows)",
                "Rare attacks caught (%)": sub.iloc[0]["rare_caught_pct"],
            })
            colors_comp.append(col)
    comp_df = pd.DataFrame(rows_comp)

    fig, ax = plt.subplots(figsize=(9.6, 5.0), dpi=180)
    bars = ax.bar(comp_df["Model"], comp_df["Rare attacks caught (%)"], color=colors_comp, width=0.52)
    ax.axvline(2.5, color="#94a3b8", linestyle="--", linewidth=1.3)
    ax.text(1.0, 99, "Head-to-head on the same 500k rows", ha="center", va="top", fontsize=9.8, fontweight="bold", color="#334155")
    ax.text(3.0, 99, "Scaled to 10M", ha="center", va="top", fontsize=9.8, fontweight="bold", color="#1d4ed8")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Rare Attacks Caught (avg %)")
    ax.set_title("Model Comparison: Same 500k Rows vs TabPFN-4 at 10M (Overall Accuracy ~98.4% for all)", fontweight="bold", pad=14)
    ax.bar_label(bars, fmt="%.1f%%", fontsize=10.5, fontweight="bold", padding=4)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "03_model_comparison_best_scale.png", bbox_inches="tight")
    plt.close(fig)

    print("Saved 3 plots to results/plots/")


if __name__ == "__main__":
    make_plots()
