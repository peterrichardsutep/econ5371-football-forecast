"""Create paper-ready forecast-comparison figures from saved numerical outputs."""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
COLORS = {"history": "#64748b", "spending": "#d97706", "recruiting": "#2563eb",
          "returning": "#0f766e", "coach": "#7c3aed"}


def save(fig, stem):
    """Write a figure to the reproducible output directory."""
    fig.savefig(FIG / f"{stem}.png", dpi=220, bbox_inches="tight")
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    """Generate the paper's calculated forecast figures."""
    result = json.loads((HERE / "cfbd_wave_results.json").read_text(encoding="utf-8"))
    names = ["A0_history", "A1_spending", "A2_recruiting", "A3_returning", "A4_prior_coach"]
    labels = ["Own history", "+ Spending", "+ Recruiting", "+ Returning production", "+ Prior coach tenure"]
    values = [result["full_period"][name]["rmse"] for name in names]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("#f8fafc")
    y = np.arange(len(labels))
    ax.axvline(values[0], color=COLORS["history"], lw=1.3, ls="--", alpha=.7)
    ax.scatter(values, y, s=100, color=[COLORS[k] for k in ["history", "spending", "recruiting", "returning", "coach"]], zorder=3)
    for yy, value in zip(y, values):
        ax.text(value + .00025, yy, f"{value:.4f}", va="center", fontsize=10)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(.172, .186)
    ax.set_xlabel("RMSE of held-out win percentage; lower is better")
    fig.suptitle("Which added information helped the forecast?", x=.07, ha="left", fontsize=16, fontweight="bold")
    ax.set_title("52 schools × 8 seasons = 416 matched predictions, 2018–2025", loc="left", fontsize=9, color="#475569", pad=14)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)
    save(fig, "figure_1_forecast_waves")

    by = pd.read_csv(HERE / "cfbd_wave_metrics_by_year.csv")
    pivot = by.pivot(index="target_year", columns="wave", values="rmse")
    fig, ax = plt.subplots(figsize=(9, 4.7))
    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("#f8fafc")
    x = pivot.index.to_numpy()
    ax.plot(x, pivot.A0_history, marker="o", lw=2.4, color=COLORS["history"], label="Own history")
    ax.plot(x, pivot.A3_returning, marker="o", lw=2.4, color=COLORS["returning"], label="+ spending, recruiting, returning production")
    ax.set_xlabel("Season held out")
    ax.set_ylabel("RMSE of win percentage")
    ax.set_title("The improvement varies by season", loc="left", fontsize=16, fontweight="bold", pad=12)
    ax.legend(frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.2)
    ax.set_xticks(x)
    save(fig, "figure_2_yearly_accuracy")
    print(FIG)


if __name__ == "__main__":
    main()
