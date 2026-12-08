"""Exploration figures used in the report.

Usage: python src/eda_figures.py   (run src/evaluate.py first for the model-comparison chart)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from features import load
from model import find_label_outliers

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
COLOR, ACCENT = "#064A56", "#D1495B"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    df = load(ROOT / "data" / "train_test.csv")
    out = find_label_outliers(df)

    # 1) Label outliers: rate vs distance, outliers ~3.5x above/below the main band.
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    ax.scatter(df.loc[~out, "distance"], df.loc[~out, "posted_rate"], s=2, alpha=0.15, color=COLOR, label="normal loads")
    ax.scatter(df.loc[out, "distance"], df.loc[out, "posted_rate"], s=6, alpha=0.7, color=ACCENT,
               label=f"flagged label outliers ({out.mean():.1%})")
    ax.set_yscale("log"); ax.set_xlabel("distance (miles)"); ax.set_ylabel("posted_rate ($, log scale)")
    ax.set_title("Posted rate vs distance", loc="left"); ax.legend(markerscale=3, frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "fig_outliers.png"); plt.close(fig)

    # 2) market_index vs lane-adjusted rate level by month: the relationship drifts over time.
    d = df[~out].copy()
    lr = np.log(d["posted_rate"] / d["distance"])
    d["resid"] = lr - lr.groupby([d["pickup"], d["delivery"], d["equipment"]]).transform("median")
    m = d.groupby(d["date"].dt.month).agg(resid=("resid", "mean"), mi=("market_index", "mean"))
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    ax.plot(m.index, (np.exp(m["resid"]) - 1) * 100, color=COLOR, marker="o", label="lane-adjusted rate level (%)")
    ax.set_xlabel("month (2025)"); ax.set_ylabel("rate vs lane median (%)", color=COLOR)
    ax2 = ax.twinx(); ax2.plot(m.index, m["mi"], color=ACCENT, marker="s", label="mean market_index")
    ax2.set_ylabel("market_index", color=ACCENT)
    ax.set_title("market_index tracked rates Jan-Jul, then decoupled Aug-Oct", loc="left")
    ax.set_xticks(m.index)
    fig.tight_layout(); fig.savefig(OUT / "fig_market_index_drift.png"); plt.close(fig)

    # 3) Model comparison (mean clean-label MAE over the 3 time folds).
    summary = OUT / "validation_summary.csv"
    if summary.is_file():
        s = pd.read_csv(summary)
        s = s[s["rows"] == "clean labels"].sort_values("MAE", ascending=False)
        fig, ax = plt.subplots(figsize=(7, 3.8), dpi=150)
        colors = [ACCENT if n == "final_blend_gbm_ridge" else COLOR for n in s["model"]]
        ax.barh(s["model"], s["MAE"], color=colors)
        for y, v in enumerate(s["MAE"]):
            ax.text(v + 2, y, f"{v:.1f}", va="center", fontsize=8)
        ax.set_xlabel("MAE ($), mean of 3 out-of-time folds, clean labels")
        ax.set_title("Model comparison", loc="left")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        fig.tight_layout(); fig.savefig(OUT / "fig_model_comparison.png"); plt.close(fig)
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
