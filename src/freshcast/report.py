"""Render charts + a markdown results page from reports/results.json.

Run:  uv run python -m freshcast.report
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path("reports")
BLUE, ORANGE, GREY, GREEN = "#2563eb", "#ea580c", "#9ca3af", "#16a34a"
MODEL_LABELS = {
    "seasonal_naive": "Seasonal naive",
    "moving_avg_7": "7-day moving avg",
    "lgbm_raw_target": "LightGBM (raw sales)",
    "lgbm_recovered_target": "LightGBM (recovered demand)",
}
POLICY_LABELS = {
    "heuristic_ma7": "Heuristic: k × 7-day avg",
    "lgbm_raw_conformal": "LightGBM raw + conformal",
    "lgbm_rec_conformal": "LightGBM recovered + conformal",
}


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)


def fig_hourly(r: dict) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.6))
    hours = range(24)
    ax.bar(hours, [100 * x for x in r["data"]["sales_share_by_hour"]], color=GREY, label="Share of daily sales")
    ax2 = ax.twinx()
    ax2.plot(
        hours,
        [100 * x for x in r["data"]["stockout_share_by_hour"]],
        color=ORANGE,
        lw=2.5,
        marker="o",
        ms=3,
        label="SKUs out of stock",
    )
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("% of daily sales")
    ax2.set_ylabel("% of SKUs out of stock", color=ORANGE)
    ax.set_title("Stockouts climb all evening: sales after ~4 PM are censored", loc="left", fontsize=11)
    _style(ax)
    ax2.spines[["top"]].set_visible(False)
    fig.legend(loc="upper right", bbox_to_anchor=(0.88, 0.88), frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_hourly_stockouts.png", dpi=150)
    plt.close(fig)


def fig_recovery(r: dict) -> None:
    rows = r["recovery_eval"]
    names = [x["method"] for x in rows]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for ax, key, title in [
        (axes[0], "wape_lost", "Error on hidden volume (WAPE)"),
        (axes[1], "wpe_lost", "Bias on hidden volume"),
    ]:
        vals = [100 * x[key] for x in rows]
        ax.bar(names, vals, color=[GREY, ORANGE, BLUE])
        for i, v in enumerate(vals):
            ax.text(i, v + (2 if v >= 0 else -6), f"{v:.1f}%", ha="center", fontsize=9)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(title, fontsize=10, loc="left")
        _style(ax)
    fig.suptitle("Recovery check: hide real stockout patterns on fully-stocked days", fontsize=11, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_recovery_eval.png", dpi=150)
    plt.close(fig)


def fig_forecast(r: dict) -> None:
    tf = r["test_forecast"]
    names = list(MODEL_LABELS)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, key, title in [(axes[0], "wape", "WAPE (lower is better)"), (axes[1], "wpe", "Bias (0 is best)")]:
        vals = [100 * tf[n]["vs_true_demand_clean_days"][key] for n in names]
        colors = [GREY, GREY, ORANGE, BLUE]
        ax.barh([MODEL_LABELS[n] for n in names], vals, color=colors)
        for i, v in enumerate(vals):
            ax.text(
                v + (0.4 if v >= 0 else -0.4), i, f"{v:.1f}%", va="center", ha="left" if v >= 0 else "right", fontsize=9
            )
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(title, fontsize=10, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_yticklabels([])
    fig.suptitle("Eval week, days fully in stock (observed sales = true demand)", fontsize=11, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_forecast_eval.png", dpi=150)
    plt.close(fig)


def fig_sim(r: dict) -> None:
    sim = r["simulation"]["shelf_life_2d"]["truth_recovered_demand"]
    names = list(POLICY_LABELS)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, key, title, scale in [
        (axes[0], "fill_rate", "Availability (fill rate)", 100),
        (axes[1], "waste_rate", "Waste (% of units ordered)", 100),
        (axes[2], "profit", "Gross profit (normalised units)", 1),
    ]:
        vals = [scale * sim[n][key] for n in names]
        ax.bar(range(3), vals, color=[GREY, ORANGE, BLUE])
        ax.set_xticks(range(3), ["Heuristic", "LGBM raw", "LGBM recovered"], fontsize=8)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:,.1f}{'%' if scale == 100 else ''}", ha="center", va="bottom", fontsize=8)
        ax.set_title(title, fontsize=10, loc="left")
        lo = min(vals)
        if key == "fill_rate":
            ax.set_ylim(lo - 5, 100)
        _style(ax)
    fig.suptitle("One simulated eval week across 50,000 SKU-stores (2-day shelf life)", fontsize=11, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_simulation.png", dpi=150)
    plt.close(fig)


def main() -> None:
    r = json.loads((OUT / "results.json").read_text())
    fig_hourly(r)
    fig_recovery(r)
    fig_forecast(r)
    fig_sim(r)
    print("charts written to reports/")


if __name__ == "__main__":
    main()
