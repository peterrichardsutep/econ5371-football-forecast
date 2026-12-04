"""Build the paper's forecast and diagnostic tables from archived outputs.

Inputs: the original refresh results and lag CSVs, rich-panel JSON results,
and saved diagnostics CSVs.
Outputs: paper_table_1_core.csv, paper_table_2_lags.csv,
paper_table_3_features.csv, paper_table_4_fit_vs_holdout.csv,
appendix_table_A1_stationarity.csv,
appendix_table_A2_residuals.csv, appendix_table_A3_coefficients.csv,
and paper_result_tables.md.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REFRESH = HERE.parent / "refresh_2026-11-23"
DIAGNOSTICS = HERE.parent / "diagnostics_2026-12-02"


def metrics(result, key):
    """Return matched holdout count and error metrics for one model."""
    row = result["full_period"][key]
    return int(row["n"]), float(row["rmse"]), float(row["mae"])


def main():
    """Write traceable paper tables with source-native precision."""
    original = json.loads((REFRESH / "results.json").read_text(encoding="utf-8"))
    cfbd = json.loads((HERE / "cfbd_wave_results.json").read_text(encoding="utf-8"))
    extra = json.loads((HERE / "extra_wave_results.json").read_text(encoding="utf-8"))
    everything = json.loads((HERE / "everything_results.json").read_text(encoding="utf-8"))
    benchmark = pd.read_csv(HERE.parent / "diagnostics_2026-12-02" / "forecast_benchmarks.csv")

    core = []
    for label in ["Last-season persistence", "AR(1)", "AR(1) + spending"]:
        row = benchmark.loc[benchmark.model.eq(label)].iloc[0]
        core.append(["Next-season win percentage", label, int(row.n), float(row.rmse), float(row.mae)])
    for label, key in [("Own spending history", "benchmark"), ("History + prior winning", "challenger")]:
        row = original["spending_reverse"][key]
        core.append(["Next log-spending", label, int(row["n"]), float(row["rmse"]), float(row["mae"])])
    core = pd.DataFrame(core, columns=["Outcome", "Model", "Holdouts", "RMSE", "MAE"])
    core.to_csv(HERE / "paper_table_1_core.csv", index=False)

    heldout = pd.read_csv(REFRESH / "ar_lag_full_history_comparison.csv")
    fits = pd.read_csv(REFRESH / "ar_lag_fits.csv")
    fits = fits.loc[fits.target_year.eq(2018), ["model", "aic", "bic"]]
    lags = heldout.merge(fits, on="model", validate="one_to_one")
    lags = lags.rename(columns={"model": "Model", "holdouts": "Holdouts", "rmse": "RMSE", "mae": "MAE", "aic": "AIC at 2018 origin", "bic": "BIC at 2018 origin"})
    lags = lags[["Model", "Holdouts", "RMSE", "MAE", "AIC at 2018 origin", "BIC at 2018 origin"]]
    lags["Model"] = lags["Model"].str.replace(r"^AR([123])", r"AR(\1)", regex=True).str.replace("+spending", " + spending", regex=False)
    lags.to_csv(HERE / "paper_table_2_lags.csv", index=False)

    feature_specs = [
        ("Own win history", cfbd, "A0_history"),
        ("+ spending", cfbd, "A1_spending"),
        ("+ recruiting", cfbd, "A2_recruiting"),
        ("+ returning production", cfbd, "A3_returning"),
        ("+ prior coach tenure", cfbd, "A4_prior_coach"),
        ("Returning model + prior PPA", extra, "E1_prior_ppa"),
        ("Returning model + prior SP+", extra, "E2_prior_sp"),
        ("All direct-source features", everything, "B2_all_direct"),
        ("All complete features", everything, "B3_all_complete"),
    ]
    features = pd.DataFrame([[label, *metrics(source, key)] for label, source, key in feature_specs], columns=["Model", "Holdouts", "RMSE", "MAE"])
    features.to_csv(HERE / "paper_table_3_features.csv", index=False)

    fitted = pd.read_csv(DIAGNOSTICS / "fitted_residuals.csv")
    fit_vs_holdout = []
    for label in ["AR(1)", "AR(1) + spending"]:
        residual = fitted.loc[fitted.model.eq(label), "residual"].to_numpy(float)
        held = benchmark.loc[benchmark.model.eq(label)].iloc[0]
        fit_vs_holdout.append([label, len(residual), float(np.sqrt(np.mean(residual ** 2))), float(np.mean(np.abs(residual))),
                               int(held.n), float(held.rmse), float(held.mae)])
    fit_vs_holdout = pd.DataFrame(fit_vs_holdout, columns=["Model", "Fitted n", "Fitted RMSE", "Fitted MAE", "Held-out n", "Held-out RMSE", "Held-out MAE"])
    fit_vs_holdout.to_csv(HERE / "paper_table_4_fit_vs_holdout.csv", index=False)

    raw_stationarity = pd.read_csv(DIAGNOSTICS / "aggregate_stationarity_screens.csv")
    stationarity = []
    for row in raw_stationarity.itertuples(index=False):
        name = "Log mean nominal spending" if row.series == "log_mean_nominal_spending" else "Mean win percentage"
        specification = "Intercept + trend" if row.deterministic == "ct" else "Intercept"
        p_value = "≥0.10" if row.test == "KPSS" else f"{row.p_value:.3f}"
        stationarity.append([name, row.test, specification, int(row.lags), f"{row.statistic:.3f}".replace("-", "−"), p_value])
    stationarity = pd.DataFrame(stationarity, columns=["Aggregate series (n = 12)", "Test", "Deterministic term", "Lag/bandwidth", "Statistic", "p-value"])
    stationarity.to_csv(HERE / "appendix_table_A1_stationarity.csv", index=False)

    lb = pd.read_csv(DIAGNOSTICS / "school_ljung_box_screens.csv")
    correlations = pd.read_csv(DIAGNOSTICS / "within_school_residual_autocorrelation.csv")
    coverage = pd.read_csv(DIAGNOSTICS / "interval_coverage.csv")
    residual_rows = []
    for model, coverage_label in [("AR(1)", "benchmark"), ("AR(1) + spending", "challenger")]:
        corr = correlations.loc[correlations.model.eq(model)].set_index("lag")
        screens = lb.loc[lb.model.eq(model)]
        flagged = {lag: int(((screens.lag == lag) & (screens.nominal_p_value < 0.05)).sum()) for lag in (1, 2)}
        cover = coverage.loc[coverage.model.eq(coverage_label)].set_index("nominal")
        residual_rows.append([model, f"{corr.loc[1, 'pooled_within_school_correlation']:.3f}".replace("-", "−"),
                              f"{corr.loc[2, 'pooled_within_school_correlation']:.3f}".replace("-", "−"),
                              f"{flagged[1]}/52", f"{flagged[2]}/52",
                              f"{cover.loc[80, 'actual']:.2f}%", f"{cover.loc[95, 'actual']:.2f}%"])
    residuals = pd.DataFrame(residual_rows, columns=["Model", "Residual corr. lag 1", "Residual corr. lag 2", "LB flags lag 1", "LB flags lag 2", "80% coverage", "95% coverage"])
    residuals.to_csv(HERE / "appendix_table_A2_residuals.csv", index=False)

    raw_coefficients = pd.read_csv(DIAGNOSTICS / "model_coefficients.csv")
    coefficients = pd.DataFrame([[row.model, row.term, int(row.n), f"{row.estimate:.4f}"] for row in raw_coefficients.itertuples(index=False)], columns=["Full-sample model", "Term", "Observations", "Estimate"])
    coefficients.to_csv(HERE / "appendix_table_A3_coefficients.csv", index=False)

    def markdown(df):
        """Format a DataFrame as a plain Markdown table without extra packages."""
        cols = list(df.columns)
        lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
        for row in df.itertuples(index=False, name=None):
            cells = [f"{value:.{2 if col.startswith(('AIC', 'BIC')) else 5}f}".replace("-", "−") if isinstance(value, float) else str(value) for col, value in zip(cols, row)]
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines)

    output = "\n\n".join([
        "# Paper results tables (generated; do not edit directly)",
        "## Table 1. Core held-out forecast comparison\n\n" + markdown(core),
        "## Table 2. Lag order and initial training information criteria\n\n" + markdown(lags),
        "## Table 3. Incremental football predictors\n\n" + markdown(features),
        "## Table 4. Fitted versus held-out win-forecast error\n\n" + markdown(fit_vs_holdout),
        "## Table A1. Aggregate stationarity screens\n\n" + markdown(stationarity),
        "## Table A2. Residual screens and interval coverage\n\n" + markdown(residuals),
        "## Table A3. Descriptive full-sample coefficients\n\n" + markdown(coefficients),
    ]) + "\n"
    (HERE / "paper_result_tables.md").write_text(output, encoding="utf-8")
    print("Wrote four results tables and three diagnostic appendix tables from archived outputs.")


if __name__ == "__main__":
    main()
