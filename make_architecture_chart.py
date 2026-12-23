"""
Generates docs/architecture.png — a clean, reproducible, watermark-free
pipeline diagram for the store-sales-ai GitHub README and portfolio site.

Usage:
    python make_architecture_chart.py
    python make_architecture_chart.py --out docs/architecture.png
"""
import argparse
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt


def draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: list[str],
    fc: str = "#f8fafc",
    ec: str = "#cbd5e1",
    title_color: str = "#0f172a",
    header_fc: str | None = None,
    title_size: float = 9.8,
    body_size: float = 8.0,
    lw: float = 1.2,
    pad: float = 0.012,
) -> None:
    """Draw a rounded card with an optional header strip and bulleted body lines."""
    card = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad={pad},rounding_size=0.018",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=2,
    )
    ax.add_patch(card)

    if header_fc:
        hdr_h = min(0.055, h * 0.28)
        hdr = mpatches.FancyBboxPatch(
            (x, y + h - hdr_h),
            w,
            hdr_h,
            boxstyle=f"round,pad={pad},rounding_size=0.015",
            facecolor=header_fc,
            edgecolor=ec,
            linewidth=lw * 0.8,
            zorder=3,
        )
        ax.add_patch(hdr)
        ax.text(
            x + w / 2,
            y + h - hdr_h / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )
        body_top = y + h - hdr_h - 0.025
    else:
        ax.text(
            x + w / 2,
            y + h - 0.028,
            title,
            ha="center",
            va="top",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )
        body_top = y + h - 0.068

    if lines:
        line_step = (body_top - (y + 0.015)) / max(len(lines), 1)
        line_step = min(line_step, 0.036)
        for i, text in enumerate(lines):
            ax.text(
                x + w / 2,
                body_top - i * line_step,
                text,
                ha="center",
                va="top",
                fontsize=body_size,
                color="#334155",
                zorder=4,
            )


def draw_arrow(ax, x1: float, y1: float, x2: float, y2: float, color: str = "#64748b", lw: float = 1.6) -> None:
    """Draw a clean straight connector arrow between pipeline stages."""
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", color=color, lw=lw),
        zorder=5,
    )


def build_architecture_diagram(out_path: Path) -> None:
    """Render the 5-stage store-sales-ai forecasting pipeline architecture."""
    fig, ax = plt.subplots(figsize=(15.0, 6.4), facecolor="#ffffff")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Title Banner
    ax.text(
        0.5,
        0.935,
        "store-sales-ai: Multi-Paradigm Forecasting Pipeline",
        ha="center",
        va="center",
        fontsize=15.5,
        fontweight="bold",
        color="#0f172a",
    )
    ax.text(
        0.5,
        0.892,
        "54 Stores × 33 Product Families  •  Strict 6-Fold Expanding Walk-Forward CV  •  Best Kaggle Public LB: 0.38789 RMSLE",
        ha="center",
        va="center",
        fontsize=9.8,
        color="#475569",
    )

    # Outer Stage Containers
    stage_y, stage_h = 0.085, 0.745

    # Stage 1: Data & Feature Backbone
    draw_box(
        ax, 0.025, stage_y, 0.165, stage_h,
        "1. DATA & FEATURES",
        [],
        fc="#f8fafc", ec="#94a3b8", header_fc="#e2e8f0", title_color="#0f172a", title_size=9.5,
    )
    draw_box(
        ax, 0.040, 0.560, 0.135, 0.175,
        "Raw CSVs (data/)",
        ["train.csv & test.csv", "stores.csv & oil.csv", "holidays_events.csv", "transactions.csv"],
        fc="#ffffff", ec="#cbd5e1", title_size=8.6, body_size=7.6, pad=0.008,
    )
    draw_box(
        ax, 0.040, 0.340, 0.135, 0.180,
        "Causal Filtering",
        ["Pre-opening store filter", "(removes S52 zero drag)", "Exact >= 16d lag safety", "Open-store YoY guard"],
        fc="#eff6ff", ec="#93c5fd", title_color="#1e40af", title_size=8.6, body_size=7.5, pad=0.008,
    )
    draw_box(
        ax, 0.040, 0.115, 0.135, 0.185,
        "60-Feature Backbone",
        ["Paydays (15th / EOM)", "Nat/Reg/Loc holidays", "Promo lags, leads, ratios", "Earthquake decay weight", "DOW & nonzero rollups"],
        fc="#ffffff", ec="#cbd5e1", title_size=8.6, body_size=7.4, pad=0.008,
    )

    # Stage 2: Parallel Model Tracks
    draw_box(
        ax, 0.220, stage_y, 0.215, stage_h,
        "2. PARALLEL MODEL TRACKS",
        [],
        fc="#f8fafc", ec="#94a3b8", header_fc="#e2e8f0", title_color="#0f172a", title_size=9.5,
    )
    draw_box(
        ax, 0.236, 0.555, 0.183, 0.185,
        "Track A: Global & Resid GBDTs",
        ["autopilot.py / longautopilot.py", "LightGBM  •  XGBoost GPU  •  CatBoost", "Direct & residual (y − roll28) targets", "Multi-seed + recency decay=450/600"],
        fc="#ffffff", ec="#93c5fd", title_color="#1d4ed8", title_size=8.5, body_size=7.3, pad=0.008,
    )
    draw_box(
        ax, 0.236, 0.340, 0.183, 0.175,
        "Track B: Family Specialists",
        ["train_forecast_models.py", "fc_lgb_global + 33 per-family", "LightGBM models (fc_lgb_fam)", "Tuned via best_params_py.json"],
        fc="#ffffff", ec="#cbd5e1", title_color="#0f172a", title_size=8.5, body_size=7.4, pad=0.008,
    )
    draw_box(
        ax, 0.236, 0.115, 0.183, 0.185,
        "Track C: Pure-Y & Hybrid TS",
        ["pure_ts_models.py / strong_ts_models.py", "AR-Seasonal  •  Fourier Ridge", "IRLS Huber-Fourier  •  ETS-DOW", "Hybrid Ridge (y + promo + holiday)"],
        fc="#f0fdf4", ec="#86efac", title_color="#166534", title_size=8.5, body_size=7.3, pad=0.008,
    )

    # Stage 3: Strict 6-Fold Walk-Forward CV
    draw_box(
        ax, 0.465, stage_y, 0.170, stage_h,
        "3. 6-FOLD WALK-FORWARD",
        [],
        fc="#f8fafc", ec="#94a3b8", header_fc="#e2e8f0", title_color="#0f172a", title_size=9.5,
    )
    folds = [
        ("F1", "Aug 16–31, 2016", 0.675),
        ("F2", "Nov 16–Dec 1, 2016", 0.580),
        ("F3", "Feb 16–Mar 3, 2017", 0.485),
        ("F4", "May 16–31, 2017", 0.390),
        ("F5", "Jul 15–30, 2017", 0.295),
        ("F6", "Jul 31–Aug 15, 2017", 0.200),
    ]
    for code, window, fy in folds:
        fc = "#dbeafe" if code in ("F2", "F3", "F4", "F5", "F6") else "#f1f5f9"
        ec = "#60a5fa" if code in ("F2", "F3", "F4", "F5", "F6") else "#cbd5e1"
        draw_box(
            ax, 0.480, fy, 0.140, 0.062,
            f"{code}: {window}",
            [],
            fc=fc, ec=ec, title_color="#1e293b", title_size=7.4, pad=0.005,
        )
    ax.text(
        0.550, 0.132,
        "F2–F6 strictly forward-only\n(weights see past folds only)",
        ha="center", va="center", fontsize=7.6, color="#334155", style="italic", zorder=4,
    )

    # Stage 4: Blending & Diversity Guard
    draw_box(
        ax, 0.665, stage_y, 0.155, stage_h,
        "4. BLEND & TS CAP",
        [],
        fc="#f8fafc", ec="#94a3b8", header_fc="#e2e8f0", title_color="#0f172a", title_size=9.5,
    )
    draw_box(
        ax, 0.680, 0.515, 0.125, 0.215,
        "Per-Family Simplex-L2",
        ["Convex FISTA solver", "Non-negative weights", "sum(w) = 1.0", "Shrunk toward global", "prior (l2 = 0.05)"],
        fc="#ffffff", ec="#cbd5e1", title_size=8.4, body_size=7.5, pad=0.008,
    )
    draw_box(
        ax, 0.680, 0.285, 0.125, 0.190,
        "Diversity Guard",
        ["Max 1 model per TS fam", "Total TS share <= 15%", "Prevents clonal collapse", "(fixes 0.39079 regression)"],
        fc="#fef2f2", ec="#fca5a5", title_color="#991b1b", title_size=8.4, body_size=7.3, pad=0.008,
    )
    draw_box(
        ax, 0.680, 0.115, 0.125, 0.130,
        "Effective Split",
        ["~85% GBDT Anchor", "~15% Diverse TS", "(Hybrid Ridge leads)"],
        fc="#ffffff", ec="#cbd5e1", title_size=8.4, body_size=7.4, pad=0.008,
    )

    # Stage 5: Calibration & Submission
    draw_box(
        ax, 0.850, stage_y, 0.125, stage_h,
        "5. CALIBRATE & EXPORT",
        [],
        fc="#f8fafc", ec="#94a3b8", header_fc="#e2e8f0", title_color="#0f172a", title_size=9.2,
    )
    draw_box(
        ax, 0.863, 0.515, 0.099, 0.215,
        "Gap Calibration",
        ["calibrate.py", "ElasticNet LogAdd", "grp = fam_promo", "expanding window", "lam=200, l1=0.03"],
        fc="#ffffff", ec="#cbd5e1", title_size=8.3, body_size=7.3, pad=0.007,
    )
    draw_box(
        ax, 0.863, 0.310, 0.099, 0.165,
        "Post-Processing",
        ["Dead-series clamp", "(21d zero + no promo)", "clip >= 0", "expm1 transform"],
        fc="#ffffff", ec="#cbd5e1", title_size=8.3, body_size=7.3, pad=0.007,
    )
    draw_box(
        ax, 0.863, 0.115, 0.099, 0.155,
        "Final Output",
        ["28,512 test rows", "Kaggle Best:", "0.38789 RMSLE"],
        fc="#dcfce7", ec="#4ade80", title_color="#14532d", title_size=8.6, body_size=7.8, pad=0.007,
    )

    # Stage Connector Arrows
    mid_y = 0.455
    draw_arrow(ax, 0.202, mid_y, 0.212, mid_y)
    draw_arrow(ax, 0.447, mid_y, 0.457, mid_y)
    draw_arrow(ax, 0.647, mid_y, 0.657, mid_y)
    draw_arrow(ax, 0.832, mid_y, 0.842, mid_y)

    # Subtle internal vertical flow arrows inside Stage 5
    draw_arrow(ax, 0.9125, 0.507, 0.9125, 0.483, color="#94a3b8", lw=1.2)
    draw_arrow(ax, 0.9125, 0.302, 0.9125, 0.278, color="#94a3b8", lw=1.2)

    # Footer
    ax.text(
        0.5,
        0.032,
        "Resumable atomic .npz checkpoints  •  Zero SciPy dependency (pure-NumPy FISTA simplex solver)  •  Windows/Drive lock-safe writes",
        ha="center",
        va="center",
        fontsize=8.4,
        color="#64748b",
    )

    plt.tight_layout(pad=0.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    print(f"Saved architecture diagram to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate docs/architecture.png for store-sales-ai.")
    parser.add_argument("--out", type=Path, default=Path("docs/architecture.png"), help="Output image path")
    args = parser.parse_args()
    try:
        build_architecture_diagram(args.out)
    except Exception as exc:
        raise RuntimeError(f"Failed to generate architecture diagram: {exc}") from exc


if __name__ == "__main__":
    main()