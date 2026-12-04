"""Backtest school-level spending time-series benchmarks.

Inputs: ../refresh_2026-11-23/panel.csv and heldout_forecasts.csv.
Outputs: spending_forecasts.csv, spending_scores.csv,
spending_yearly_scores.csv, and spending_arima_matched_scores.csv in this folder.
The exercise uses only fiscal years before each target year's financial value.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA


HERE = Path(__file__).resolve().parent
REFRESH = HERE.parent / "refresh_2026-11-23"


def score(frame: pd.DataFrame) -> pd.DataFrame:
    """Summarize errors by model without filling failed ARIMA forecasts."""
    rows = []
    for model, group in frame.groupby("model"):
        valid = group.dropna(subset=["forecast"])
        error = valid["actual"] - valid["forecast"]
        rows.append({
            "model": model,
            "forecasts": len(valid),
            "missing": len(group) - len(valid),
            "rmse": float(np.sqrt(np.mean(error**2))),
            "mae": float(np.mean(np.abs(error))),
        })
    return pd.DataFrame(rows).sort_values("model")


def arima_forecast(history: np.ndarray) -> tuple[float, bool]:
    """Fit one ARIMA(1,1,0) without drift; flag failed convergence."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = ARIMA(history, order=(1, 1, 0), trend="n").fit()
        converged = bool(fitted.mle_retvals.get("converged", False))
        forecast = float(fitted.forecast(steps=1)[0]) if converged else np.nan
        return forecast, converged
    except (ValueError, np.linalg.LinAlgError):
        return np.nan, False


def main() -> None:
    """Create matched 2018–2024 forecasts for all 52 schools."""
    panel = pd.read_csv(REFRESH / "panel.csv")
    saved = pd.read_csv(REFRESH / "heldout_forecasts.csv")
    saved = saved[saved["exercise"].eq("spending_reverse")].copy()
    schools = sorted(panel["school"].unique())
    if len(schools) != 52:
        raise ValueError("Expected exactly 52 schools")
    rows = []
    for school in schools:
        series = panel[panel["school"].eq(school)].sort_values("fiscal_year")
        if series["fiscal_year"].tolist() != list(range(2014, 2026)):
            raise ValueError(f"Incomplete fiscal-year history: {school}")
        for target_year in range(2018, 2025):
            target_fy = target_year + 1
            past = series[series["fiscal_year"].lt(target_fy)]["log_spending"].to_numpy(float)
            actual = float(series.loc[series["fiscal_year"].eq(target_fy), "log_spending"].iloc[0])
            if len(past) < 5:
                raise ValueError(f"Insufficient history: {school}, FY{target_fy}")
            # The random walk is ARIMA(0,1,0) without drift; the drift rule
            # extrapolates only the average growth known at this origin.
            forecasts = {
                "last-year spending (RW)": float(past[-1]),
                "random walk + drift": float(past[-1] + (past[-1] - past[0]) / (len(past) - 1)),
            }
            arima, converged = arima_forecast(past)
            forecasts["ARIMA(1,1,0)"] = arima
            for model, prediction in forecasts.items():
                rows.append({"school": school, "target_year": target_year,
                             "target_fy": target_fy, "model": model,
                             "actual": actual, "forecast": prediction,
                             "train_years": len(past),
                             "converged": converged if model == "ARIMA(1,1,0)" else True})

    # Match the two existing pooled panel forecasts on precisely the same
    # school-year outcomes; refuse to compare if the source alignment differs.
    for model, prior in (("panel own-history AR(1)", "benchmark"),
                         ("panel AR(1) + wins", "challenger")):
        part = saved[saved["model"].eq(prior)]
        for row in part.itertuples():
            actual = float(row.actual)
            expected = panel.loc[panel["school"].eq(row.school)
                                 & panel["fiscal_year"].eq(row.target_year + 1), "log_spending"]
            if len(expected) != 1 or not np.isclose(actual, expected.iloc[0], atol=1e-9):
                raise ValueError(f"Outcome mismatch: {row.school}, {row.target_year}")
            rows.append({"school": row.school, "target_year": row.target_year,
                         "target_fy": row.target_year + 1, "model": model,
                         "actual": actual, "forecast": float(row.forecast),
                         "train_years": np.nan, "converged": True})

    forecasts = pd.DataFrame(rows).sort_values(["model", "target_year", "school"])
    counts = forecasts.groupby("model").size()
    if not counts.eq(364).all():
        raise ValueError(f"Unmatched forecast counts: {counts.to_dict()}")
    results = score(forecasts)
    yearly = []
    for target_year, group in forecasts.groupby("target_year"):
        part = score(group)
        part.insert(0, "target_year", target_year)
        yearly.append(part)
    forecasts.to_csv(HERE / "spending_forecasts.csv", index=False)
    results.to_csv(HERE / "spending_scores.csv", index=False)
    pd.concat(yearly, ignore_index=True).to_csv(HERE / "spending_yearly_scores.csv", index=False)
    arima_keys = forecasts.loc[
        forecasts["model"].eq("ARIMA(1,1,0)") & forecasts["forecast"].notna(),
        ["school", "target_year"],
    ]
    matched = forecasts.merge(arima_keys, on=["school", "target_year"], how="inner")
    score(matched).to_csv(HERE / "spending_arima_matched_scores.csv", index=False)
    print(results.to_string(index=False, float_format=lambda x: f"{x:.5f}"))


if __name__ == "__main__":
    main()
