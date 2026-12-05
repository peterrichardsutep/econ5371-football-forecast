"""Re-score the core retrospective forecasts using FY2025 purchasing-power dollars.

CPIAUCSL is averaged over July-June for each labeled fiscal year. This is a
common fiscal-year proxy, not a school-specific audit of fiscal closing dates.
The original nominal model remains saved separately in results.json.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from rebuild_updated_forecast import make_panel, metrics, score


ROOT = Path(__file__).resolve().parent


def fiscal_cpi():
    """Align annual CPI observations with fiscal reporting years."""
    cpi = pd.read_csv(ROOT / "raw" / "CPIAUCSL_2013_2025.csv")
    cpi["observation_date"] = pd.to_datetime(cpi["observation_date"])
    cpi["CPIAUCSL"] = pd.to_numeric(cpi["CPIAUCSL"], errors="raise")
    cpi["fiscal_year"] = cpi.observation_date.dt.year + (cpi.observation_date.dt.month >= 7).astype(int)
    selected = cpi[cpi.fiscal_year.between(2014, 2025)]
    grouped = selected.groupby("fiscal_year", as_index=False).agg(
        cpi_mean=("CPIAUCSL", "mean"), months=("CPIAUCSL", "size")
    )
    if len(grouped) != 12 or not grouped.months.eq(12).all():
        raise ValueError("CPI does not cover all 12 months of each FY2014-FY2025 proxy")
    return grouped


def main():
    """Recalculate the forecast comparison with inflation-adjusted spending."""
    panel = make_panel()
    cpi = fiscal_cpi()
    base = float(cpi.loc[cpi.fiscal_year.eq(2025), "cpi_mean"].iloc[0])
    panel = panel.merge(cpi, on="fiscal_year", validate="many_to_one")
    panel["real_spending_fy2025"] = panel.spending * base / panel.cpi_mean
    panel["log_real_spending"] = np.log(panel.real_spending_fy2025)
    panel = panel.sort_values(["school", "season"])
    panel["log_real_spending_next"] = panel.groupby("school").log_real_spending.shift(-1)
    panel["log_real_spending_growth"] = panel.groupby("school").log_real_spending.diff()

    wins = score(panel, "wins_real_spending", "win_next", "win_pct", "log_real_spending")
    growth = score(panel, "wins_real_spending_growth", "win_next", "win_pct", "log_real_spending_growth")
    reverse = score(panel, "real_spending_reverse", "log_real_spending_next", "log_real_spending", "win_pct", last_target=2024)
    forecasts = pd.concat([wins, growth, reverse], ignore_index=True)
    forecasts.to_csv(ROOT / "inflation_sensitivity_forecasts.csv", index=False)
    cpi.to_csv(ROOT / "inflation_sensitivity_fiscal_cpi.csv", index=False)

    nominal = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
    result = {
        "cpi_source": "Archived FRED CPIAUCSL monthly CSV in raw/",
        "cpi_alignment": "July of preceding calendar year through June of labeled fiscal year",
        "base_year": "FY2025 purchasing-power dollars",
        "school_fiscal_closing_dates_verified": False,
        "wins_real_spending": metrics(wins),
        "wins_real_spending_growth": metrics(growth),
        "real_spending_reverse": metrics(reverse),
        "nominal_wins": nominal["wins_level"]["all_2018_2025"],
        "nominal_reverse": nominal["spending_reverse"],
    }
    (ROOT / "inflation_sensitivity_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
