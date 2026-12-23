"""
Generates docs/progression.png summarizing the store-sales-ai validation (F2..F6)
and Kaggle Public Leaderboard RMSLE progression for GitHub and portfolio use.

Usage:
    python make_progression_chart.py
    python make_progression_chart.py --out docs/progression.png
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def build_chart(out_path: Path) -> None:
    """Create a two-panel figure showing F2..F6 CV and Kaggle LB milestones."""
    # Exact F2..F6 Clean Open-Store RMSLE results from store-sales-ai runs
    cv_labels = [
        "Baseline\n(7 GBDT + 5 TS)",
        "ts_autopilot\n(AR clones, 25.5% TS)",
        "longautopilot P1\n(1/fam TS, 15% cap)",
        "+ lgb_l2_deep_s42\n(8 GBDT + 5 TS)",
        "+ lgb_l2_deep_d450\n(9 GBDT + 5 TS)",
        "+ xgb_l2_d7_resid\n(10 GBDT + 5 TS)",
    ]
    cv_uncal = [0.41903, 0.41890, 0.41799, 0.41799, 0.41807, 0.41816]
    cv_cal = [np.nan, 0.41775, 0.41704, 0.41704, 0.41714, 0.41719]

    # Exact Kaggle Public LB scores for store-sales-ai submissions
    lb_labels = [
        "ts_autopilot.csv\n(Clonal AR, 25.5% TS)",
        "submission_best_8model.csv\n(GBDT + Pure-Y TS)",
    ]
    lb_scores = [0.39079, 0.38789]
    lb_colors = ["#d95f5f", "#2e9f6b"]

    plt.rcParams.update({
        "font.family": "sans-serif",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2,
        figsize=(13.5, 5.4),
        gridspec_kw={"width_ratios": [2.2, 1.0]},
        facecolor="#ffffff",
    )
    fig.suptitle(
        "store-sales-ai: Validation & Kaggle Leaderboard Progression (Lower is Better)",
        fontsize=14,
        fontweight="bold",
        color="#0f172a",
        y=0.98,
    )

    # --- Panel 1: Strict Forward-Only F2..F6 Clean Open-Store RMSLE ---
    x = np.arange(len(cv_labels))
    width = 0.36

    bars_uncal = ax1.bar(
        x - width / 2, cv_uncal, width,
        label="Uncalibrated (PerFam Simplex-L2)",
        color="#64748b", alpha=0.88, edgecolor="none", zorder=3,
    )

    cal_mask = ~np.isnan(cv_cal)
    bars_cal = ax1.bar(
        x[cal_mask] + width / 2, np.array(cv_cal)[cal_mask], width,
        label="Calibrated (LogAdd fam_promo)",
        color="#2563eb", alpha=0.92, edgecolor="none", zorder=3,
    )

    # Annotate bar values
    for bar, val in zip(bars_uncal, cv_uncal):
        ax1.text(
            bar.get_x() + bar.get_width() / 2, val + 0.00012,
            f"{val:.5f}", ha="center", va="bottom",
            fontsize=8.2, color="#334155", rotation=90,
        )
    for bar, val in zip(bars_cal, np.array(cv_cal)[cal_mask]):
        ax1.text(
            bar.get_x() + bar.get_width() / 2, val + 0.00012,
            f"{val:.5f}", ha="center", va="bottom",
            fontsize=8.2, color="#1d4ed8", fontweight="bold", rotation=90,
        )

    ax1.set_title("Strict Forward-Only F2–F6 Clean RMSLE", fontsize=11.5, fontweight="bold", color="#1e293b", pad=12)
    ax1.set_ylabel("RMSLE (log1p sales)", fontsize=10, color="#334155")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cv_labels, fontsize=8.5, color="#334155")
    ax1.set_ylim(0.4158, 0.4203)
    ax1.yaxis.grid(True, linestyle="--", alpha=0.45, color="#cbd5e1", zorder=0)
    ax1.legend(loc="upper right", frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0", fontsize=8.8)

    # --- Panel 2: Kaggle Public Leaderboard RMSLE ---
    xl = np.arange(len(lb_labels))
    lb_bars = ax2.bar(xl, lb_scores, width=0.52, color=lb_colors, alpha=0.92, zorder=3)

    for bar, val in zip(lb_bars, lb_scores):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, val + 0.00025,
            f"{val:.5f}", ha="center", va="bottom",
            fontsize=10, fontweight="bold", color="#0f172a",
        )

    # Annotate the improvement gap
    ax2.annotate(
        "-0.00290",
        xy=(1, 0.38789), xytext=(0.5, 0.38945),
        ha="center", va="center", fontsize=9.2, fontweight="bold", color="#166534",
        arrowprops=dict(arrowstyle="->", color="#166534", lw=1.2),
    )

    ax2.set_title("Kaggle Public Leaderboard", fontsize=11.5, fontweight="bold", color="#1e293b", pad=12)
    ax2.set_ylabel("Public LB RMSLE", fontsize=10, color="#334155")
    ax2.set_xticks(xl)
    ax2.set_xticklabels(lb_labels, fontsize=8.8, color="#334155")
    ax2.set_ylim(0.3855, 0.3925)
    ax2.yaxis.grid(True, linestyle="--", alpha=0.45, color="#cbd5e1", zorder=0)

    # Footnote
    fig.text(
        0.5, 0.012,
        "Data: Kaggle Store Sales (Favorita) • 54 stores × 33 families • Expanding 6-fold walk-forward CV",
        ha="center", fontsize=8.8, color="#64748b",
    )

    plt.tight_layout(rect=[0, 0.035, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    print(f"Saved chart to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate README progression chart for store-sales-ai.")
    parser.add_argument("--out", type=Path, default=Path("docs/progression.png"), help="Output image path")
    args = parser.parse_args()
    try:
        build_chart(args.out)
    except Exception as exc:
        raise RuntimeError(f"Failed to generate progression chart: {exc}") from exc


if __name__ == "__main__":
    main()