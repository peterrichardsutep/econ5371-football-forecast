"""Reproduce focused diagnostics and figures for the ECON 5371 panel study.

Inputs: sibling refresh_2026-11-23 panel, annual summary, forecasts, and results.
Outputs: CSV/JSON diagnostics and PNG figures in this directory.
The short annual panel limits classical single-series test interpretation.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import jarque_bera
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import adfuller, kpss


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "refresh_2026-11-23"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
BLUE = "#205781"
ORANGE = "#B65C32"
GRAY = "#57636B"


def style() -> None:
    """Apply a restrained, consistent plot style."""
    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 180,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 10, "axes.titlesize": 12})


def fit_residuals(panel: pd.DataFrame, spending: bool) -> pd.DataFrame:
    """Refit the full-sample school-intercept model independently with OLS."""
    frame = panel[panel.season.between(2013, 2024)].copy()
    schools = sorted(frame.school.unique())
    indicators = pd.get_dummies(pd.Categorical(frame.school, categories=schools), dtype=float)
    x = np.column_stack([indicators.to_numpy(), frame.win_pct.to_numpy(float)])
    if spending:
        x = np.column_stack([x, frame.log_spending.to_numpy(float)])
    y = frame.win_next.to_numpy(float)
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    frame["fitted"] = x @ beta
    frame["residual"] = y - frame.fitted.to_numpy(float)
    frame["model"] = "AR(1) + spending" if spending else "AR(1)"
    return frame[["school", "season", "model", "win_next", "fitted", "residual"]]


def coefficient_summary(panel: pd.DataFrame) -> pd.DataFrame:
    """Save full-sample common slopes without causal or iid-SE claims."""
    frame = panel[panel.season.between(2013, 2024)]
    schools = sorted(frame.school.unique())
    dummies = pd.get_dummies(pd.Categorical(frame.school, categories=schools), dtype=float)
    base = np.column_stack([dummies.to_numpy(), frame.win_pct.to_numpy(float)])
    y = frame.win_next.to_numpy(float)
    rows = []
    for model, x, names in [
        ("AR(1)", base, ["prior win percentage"]),
        ("AR(1) + spending", np.column_stack([base, frame.log_spending.to_numpy(float)]),
         ["prior win percentage", "log football spending"]),
    ]:
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        for term, value in zip(names, beta[-len(names):]):
            rows.append({"model": model, "term": term, "estimate": float(value),
                         "n": len(frame), "school_intercepts": len(schools),
                         "note": "descriptive full-sample estimate; no causal interpretation"})
    return pd.DataFrame(rows)


def aggregate_stationarity(annual: pd.DataFrame) -> pd.DataFrame:
    """Run descriptive ADF/KPSS checks on 12 annual sample means."""
    specs = [
        ("log_mean_nominal_spending", np.log(annual.mean_nominal_spending.to_numpy(float)), "ct"),
        ("mean_win_pct", annual.mean_win_pct.to_numpy(float), "c"),
    ]
    rows = []
    for name, values, regression in specs:
        for adf_lag in (0, 1):
            result = adfuller(values, maxlag=adf_lag, regression=regression,
                              autolag=None, result_object=False)
            rows.append({"series": name, "n": len(values), "test": "ADF",
                         "null": "unit root", "deterministic": regression,
                         "lags": adf_lag, "statistic": result[0], "p_value": result[1],
                         "p_value_note": "MacKinnon approximation; very low power at n=12"})
        for bandwidth in (1, 2):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = kpss(values, regression=regression, nlags=bandwidth)
            bound = any("outside" in str(w.message) and "range" in str(w.message)
                        for w in caught)
            rows.append({"series": name, "n": len(values), "test": "KPSS",
                         "null": "level stationarity" if regression == "c" else "trend stationarity",
                         "deterministic": regression, "lags": bandwidth,
                         "statistic": result[0], "p_value": result[1],
                         "p_value_note": "lookup-table bound" if bound else "lookup-table interpolation; n=12"})
    return pd.DataFrame(rows)


def school_ljung_box(residuals: pd.DataFrame) -> pd.DataFrame:
    """Compute school-by-school Ljung-Box screens at feasible short lags."""
    rows = []
    for (model, school), frame in residuals.groupby(["model", "school"]):
        values = frame.sort_values("season").residual.to_numpy(float)
        checks = acorr_ljungbox(values, lags=[1, 2], model_df=0, return_df=True)
        for lag in (1, 2):
            rows.append({"model": model, "school": school, "n": len(values),
                         "lag": lag, "lb_statistic": checks.loc[lag, "lb_stat"],
                         "nominal_p_value": checks.loc[lag, "lb_pvalue"],
                         "interpretation": "descriptive screen only: T=12, school effects estimated"})
    return pd.DataFrame(rows)


def within_school_correlations(residuals: pd.DataFrame) -> pd.DataFrame:
    """Calculate residual autocorrelation magnitudes within each school."""
    rows = []
    for model, frame in residuals.groupby("model"):
        ordered = frame.sort_values(["school", "season"]).copy()
        for lag in (1, 2, 3):
            ordered["lagged"] = ordered.groupby("school").residual.shift(lag)
            pairs = ordered.dropna(subset=["lagged"])
            rows.append({"model": model, "lag": lag, "pairs": len(pairs),
                         "pooled_within_school_correlation": pairs.residual.corr(pairs.lagged)})
    return pd.DataFrame(rows)


def forecast_benchmarks(panel: pd.DataFrame, forecasts: pd.DataFrame) -> pd.DataFrame:
    """Compare the fitted models with a no-estimation persistence forecast."""
    main = forecasts[forecasts.exercise.eq("wins_level")]
    rows = []
    for model, frame in main.groupby("model"):
        error = frame.actual.to_numpy(float) - frame.forecast.to_numpy(float)
        rows.append({"model": "AR(1) + spending" if model == "challenger" else "AR(1)",
                     "n": len(error), "rmse": float(np.sqrt(np.mean(error ** 2))),
                     "mae": float(np.mean(np.abs(error)))})
    naive = panel[panel.season.between(2017, 2024)]
    error = naive.win_next.to_numpy(float) - naive.win_pct.to_numpy(float)
    rows.append({"model": "Last-season persistence", "n": len(error),
                 "rmse": float(np.sqrt(np.mean(error ** 2))),
                 "mae": float(np.mean(np.abs(error)))})
    return pd.DataFrame(rows)


def yearly_loss_differences(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Retain paired annual loss differences without imposing a DM p-value."""
    main = forecasts[forecasts.exercise.eq("wins_level")]
    paired = main.pivot(index=["school", "target_year"], columns="model",
                        values=["actual", "forecast"])
    if not np.allclose(paired["actual"]["benchmark"], paired["actual"]["challenger"]):
        raise AssertionError("Models do not share the same observed outcomes")
    actual = paired["actual"]["benchmark"]
    e_base = actual - paired["forecast"]["benchmark"]
    e_spend = actual - paired["forecast"]["challenger"]
    d = (e_spend ** 2 - e_base ** 2).rename("spending_minus_benchmark_squared_loss")
    return d.reset_index().groupby("target_year", as_index=False).agg(
        schools=("school", "nunique"),
        mean_squared_loss_difference=("spending_minus_benchmark_squared_loss", "mean"))


def draw_figures(annual: pd.DataFrame, forecasts: pd.DataFrame,
                 residual_acf: pd.DataFrame, yearly_loss: pd.DataFrame) -> None:
    """Save source-labeled, paper-ready descriptive figures."""
    style()
    fig, axes = plt.subplots(2, 1, figsize=(7.3, 6), sharex=True)
    axes[0].plot(annual.fiscal_year, annual.mean_nominal_spending / 1e6,
                 marker="o", color=BLUE)
    axes[0].set_ylabel("USD millions")
    axes[0].set_title("Mean reported football spending, 52 schools")
    axes[1].plot(annual.fiscal_year, annual.mean_win_pct * 100,
                 marker="o", color=ORANGE)
    axes[1].set_ylabel("Win percentage (%)")
    axes[1].set_xlabel("Fiscal year (win percentage from prior fall season)")
    axes[1].set_title("Mean football win percentage, same schools")
    fig.text(0.05, 0.01, "Source: Knight–Newhouse workbook and saved football records. Nominal dollars; descriptive sample means.", fontsize=7, color=GRAY)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(FIG / "figure_1_raw_series.png")
    plt.close(fig)

    comparison = pd.read_csv(DATA / "ar_lag_full_history_comparison.csv")
    order = ["AR1", "AR1+spending", "AR2", "AR2+spending", "AR3", "AR3+spending"]
    comparison = comparison.set_index("model").loc[order].reset_index()
    fig, ax = plt.subplots(figsize=(7.3, 4.4))
    x = np.arange(len(comparison))
    colors = [BLUE if "spending" not in v else ORANGE for v in comparison.model]
    ax.barh(x, comparison.rmse * 100, color=colors)
    ax.set_yticks(x, [v.replace("AR", "AR(").replace("+", ") + ") if "+" in v else v.replace("AR", "AR(") + ")" for v in comparison.model])
    ax.invert_yaxis()
    ax.set_xlabel("Held-out RMSE (percentage points of win percentage)")
    ax.set_title("One-season-ahead forecast error by lag order")
    for i, value in enumerate(comparison.rmse * 100):
        ax.text(value + 0.08, i, f"{value:.2f}", va="center", fontsize=8)
    ax.set_xlim(0, max(comparison.rmse * 100) + 2.5)
    fig.text(0.04, 0.01, "Source: saved 2018–2025 forecasts; 416 school-seasons per model. Comparison is exploratory.", fontsize=7, color=GRAY)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(FIG / "figure_2_model_comparison.png")
    plt.close(fig)

    main = forecasts[forecasts.exercise.eq("wins_level")].copy()
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.3), sharex=True, sharey=True)
    for ax, (model, title, color) in zip(axes, [("benchmark", "AR(1) school-history", BLUE),
                                                ("challenger", "AR(1) + spending", ORANGE)]):
        part = main[main.model.eq(model)]
        ax.scatter(part.actual * 100, part.forecast * 100, s=12, alpha=0.45, color=color)
        ax.plot([0, 100], [0, 100], linestyle="--", color=GRAY, linewidth=1)
        ax.set_title(title)
        ax.set_xlabel("Actual win percentage (%)")
    axes[0].set_ylabel("Forecast win percentage (%)")
    fig.suptitle("Held-out forecasts versus observed outcomes")
    fig.text(0.05, 0.01, "Source: saved 2018–2025 forecasts; 416 observed school-seasons in each panel.", fontsize=7, color=GRAY)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(FIG / "figure_3_actual_vs_forecast.png")
    plt.close(fig)

    coverage = []
    for model, frame in main.groupby("model"):
        for nominal in (80, 95):
            actual = 100 * np.mean((frame.actual >= frame[f"lo{nominal}"]) &
                                   (frame.actual <= frame[f"hi{nominal}"]))
            coverage.append({"model": model, "nominal": nominal, "actual": actual})
    coverage = pd.DataFrame(coverage)
    coverage.to_csv(HERE / "interval_coverage.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.7, 4.2))
    x = np.arange(2)
    width = 0.28
    for idx, (model, color) in enumerate((("benchmark", BLUE), ("challenger", ORANGE))):
        vals = coverage[coverage.model.eq(model)].sort_values("nominal").actual.to_numpy()
        ax.bar(x + (idx - .5) * width, vals, width, label=model, color=color)
    ax.scatter(x, [80, 95], marker="_", s=600, linewidths=2, color="black", label="nominal target")
    ax.set_xticks(x, ["80% interval", "95% interval"])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Observed coverage (%)")
    ax.set_title("Forecast intervals missed more often than advertised")
    ax.legend(frameon=False, fontsize=8)
    fig.text(0.05, 0.01, "Source: saved held-out intervals; 416 outcomes per model. Bounds use earlier fitted-error quantiles.", fontsize=7, color=GRAY)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(FIG / "figure_4_interval_coverage.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.7, 4))
    for model, color in (("AR(1)", BLUE), ("AR(1) + spending", ORANGE)):
        part = residual_acf[residual_acf.model.eq(model)]
        ax.plot(part.lag, part.pooled_within_school_correlation,
                marker="o", label=model, color=color)
    ax.axhline(0, color=GRAY, linewidth=.8)
    ax.set_xticks([1, 2, 3])
    ax.set_xlabel("Within-school residual lag (seasons)")
    ax.set_ylabel("Pooled pair correlation")
    ax.set_title("Residual autocorrelation magnitudes")
    ax.legend(frameon=False)
    fig.text(0.05, 0.01, "Source: full-sample fitted residuals. Descriptive panel correlations; no single-series confidence band.", fontsize=7, color=GRAY)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(FIG / "figure_5_residual_autocorrelation.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.axhline(0, color=GRAY, linewidth=.9)
    ax.bar(yearly_loss.target_year, yearly_loss.mean_squared_loss_difference,
           color=[ORANGE if v > 0 else BLUE for v in yearly_loss.mean_squared_loss_difference])
    ax.set_xticks(yearly_loss.target_year)
    ax.tick_params(axis="x", labelrotation=45, labelsize=9)
    ax.set_xlabel("Forecast target season")
    ax.set_ylabel("Mean squared-loss difference")
    ax.set_title("Spending model minus school-history benchmark")
    fig.text(0.05, 0.01, "Positive values favor the benchmark. Paired 52-school averages; descriptive, no DM inference.", fontsize=7, color=GRAY)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(FIG / "figure_6_yearly_loss_difference.png")
    plt.close(fig)


def main() -> None:
    """Run the checks and save their definitions, values, and limitations."""
    panel = pd.read_csv(DATA / "panel.csv")
    annual = pd.read_csv(DATA / "annual_summary.csv")
    forecasts = pd.read_csv(DATA / "heldout_forecasts.csv")
    saved = json.loads((DATA / "results.json").read_text(encoding="utf-8"))
    residuals = pd.concat([fit_residuals(panel, False), fit_residuals(panel, True)])
    residuals.to_csv(HERE / "fitted_residuals.csv", index=False)
    coefficients = coefficient_summary(panel)
    coefficients.to_csv(HERE / "model_coefficients.csv", index=False)
    stationarity = aggregate_stationarity(annual)
    stationarity.to_csv(HERE / "aggregate_stationarity_screens.csv", index=False)
    lb = school_ljung_box(residuals)
    lb.to_csv(HERE / "school_ljung_box_screens.csv", index=False)
    acf = within_school_correlations(residuals)
    acf.to_csv(HERE / "within_school_residual_autocorrelation.csv", index=False)
    benchmarks = forecast_benchmarks(panel, forecasts)
    benchmarks.to_csv(HERE / "forecast_benchmarks.csv", index=False)
    yearly_loss = yearly_loss_differences(forecasts)
    yearly_loss.to_csv(HERE / "yearly_loss_differences.csv", index=False)
    draw_figures(annual, forecasts, acf, yearly_loss)
    checks = {}
    for model, key in (("AR(1)", "benchmark"), ("AR(1) + spending", "challenger")):
        part = residuals[residuals.model.eq(model)]
        rmse = float(np.sqrt(np.mean(part.residual.to_numpy() ** 2)))
        expected = saved["full_sample_diagnostics_through_2024_post_evaluation"][key]["in_sample_rmse"]
        if not np.isclose(rmse, expected, atol=1e-12):
            raise AssertionError(f"Independent refit mismatch for {model}: {rmse} vs {expected}")
        checks[model] = {"full_sample_fit_n": len(part), "in_sample_rmse": rmse,
                         "school_lb_lag1_nominal_p_below_0_05": int(((lb.model == model) & (lb.lag == 1) & (lb.nominal_p_value < .05)).sum()),
                         "school_lb_lag2_nominal_p_below_0_05": int(((lb.model == model) & (lb.lag == 2) & (lb.nominal_p_value < .05)).sum()),
                         "pooled_jarque_bera_descriptive_only": {"statistic": float(jarque_bera(part.residual).statistic),
                                                                  "nominal_p_value": float(jarque_bera(part.residual).pvalue)}}
    receipt = {"checked_against": "results.json full-sample in-sample RMSE",
               "source_rows": len(panel), "annual_years": len(annual),
               "coefficient_rows": len(coefficients),
               "persistence_benchmark": benchmarks[benchmarks.model.eq("Last-season persistence")].iloc[0].to_dict(),
               "limits": ["ADF/KPSS are on 12 aggregate annual means, not a panel stationarity test.",
                          "School Ljung-Box p-values are nominal screens with T=12 and estimated school effects; no panel white-noise conclusion.",
                          "Pooled Jarque-Bera is descriptive only because residuals are dependent and win percentage is bounded.",
                          "Forecast comparisons use the same holdout period for exploratory model selection.",
                          "Spending publication vintages are unverified; this is retrospective."],
               "models": checks}
    (HERE / "diagnostic_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
