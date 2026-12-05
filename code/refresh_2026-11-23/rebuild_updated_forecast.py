"""Rebuild the 52-school retrospective forecasts after finance_normalized.csv exists.

Input:
  finance_normalized.csv: school,fiscal_year,football_spending,source_provenance
  ../analysis_2026-11-20/raw/standings.csv: historical school outcomes
  espn_school_records_2022_2025.csv: new outcomes with 2022 bridge
Output:
  panel.csv, heldout_forecasts.csv, results.json in this directory

Financial FY t+1 is aligned to the fall t season. Each target year is scored
only with earlier target years in the fitting sample. This is retrospective:
the finance-report publication vintage is not verified for every school.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "analysis_2026-11-20"
SCHOOLS = sorted(json.loads((OLD / "crosswalk_results.json").read_text())["finance_crosswalk"])


def root_mean_square(actual, predicted):
    """Compute root mean squared error for observed and predicted values."""
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))


def design(frame, *features):
    """Construct predictors and school indicators for the panel regression."""
    dummies = pd.get_dummies(pd.Categorical(frame.school, categories=SCHOOLS), dtype=float)
    dummies.index = frame.index
    parts = [dummies]
    for feature in features:
        parts.append(frame[[feature]].astype(float))
    return pd.concat(parts, axis=1).to_numpy(dtype=float)


def make_panel():
    """Match spending reports to football seasons and create forecast targets."""
    fin = pd.read_csv(ROOT / "finance_normalized.csv")
    required = {"school", "fiscal_year", "football_spending", "source_provenance"}
    if not required.issubset(fin.columns):
        raise ValueError(f"Finance file missing columns: {required - set(fin.columns)}")
    fin = fin[fin.school.isin(SCHOOLS)].copy()
    fin.fiscal_year = pd.to_numeric(fin.fiscal_year, errors="raise").astype(int)
    fin.football_spending = pd.to_numeric(fin.football_spending, errors="raise")
    if fin.duplicated(["school", "fiscal_year"]).any():
        raise ValueError("Duplicate school-fiscal-year finance rows")
    expected = pd.MultiIndex.from_product([SCHOOLS, range(2014, 2026)], names=["school", "fiscal_year"])
    observed = pd.MultiIndex.from_frame(fin[["school", "fiscal_year"]])
    missing = expected.difference(observed)
    if len(missing):
        raise ValueError(f"Missing {len(missing)} finance rows; first: {list(missing[:12])}")
    fin = fin[fin.fiscal_year.between(2014, 2025)].copy()
    if fin.football_spending.isna().any() or (fin.football_spending <= 0).any():
        raise ValueError("Missing or nonpositive football spending")
    fin["season"] = fin.fiscal_year - 1
    fin = fin.rename(columns={"football_spending": "spending"})

    old = pd.read_csv(OLD / "raw" / "standings.csv")
    old = old[old.school.isin(SCHOOLS) & old.year.between(2013, 2022)]
    old = old[["school", "year", "wins", "losses", "winning_pct"]].rename(
        columns={"year": "season", "winning_pct": "win_pct"}
    )
    new = pd.read_csv(ROOT / "espn_school_records_2022_2025.csv")
    new = new[new.school.isin(SCHOOLS) & new.season.between(2023, 2025)]
    new = new[["school", "season", "wins", "losses", "win_pct"]].copy()
    # Historical Sports Reference source stores win percentage to 3 decimals.
    new["win_pct"] = new.win_pct.round(3)
    wins = pd.concat([old, new], ignore_index=True)
    if wins.duplicated(["school", "season"]).any():
        raise ValueError("Duplicate school-season football rows")
    expected_wins = pd.MultiIndex.from_product([SCHOOLS, range(2013, 2026)], names=["school", "season"])
    observed_wins = pd.MultiIndex.from_frame(wins[["school", "season"]])
    missing_wins = expected_wins.difference(observed_wins)
    if len(missing_wins):
        raise ValueError(f"Missing {len(missing_wins)} win rows: {list(missing_wins[:12])}")
    wins = wins.sort_values(["school", "season"])
    wins["win_next"] = wins.groupby("school").win_pct.shift(-1)

    panel = fin.merge(wins, on=["school", "season"], how="left", validate="one_to_one")
    panel = panel.sort_values(["school", "season"])
    panel["log_spending"] = np.log(panel.spending)
    panel["log_spending_next"] = panel.groupby("school").log_spending.shift(-1)
    panel["log_spending_growth"] = panel.groupby("school").log_spending.diff()
    if panel.win_next.isna().any():
        raise ValueError("Missing next-season win percentage")
    return panel


def score(panel, label, target, own, extra=None, first_target=2018, last_target=2025):
    """Produce expanding-window forecasts for one outcome and model pair."""
    rows = []
    for target_year in range(first_target, last_target + 1):
        last_train_season = target_year - 2
        test_season = target_year - 1
        predictors = [own] + ([extra] if extra else [])
        train = panel[panel.season.between(2013, last_train_season)].dropna(subset=[target] + predictors)
        test = panel[panel.season.eq(test_season)].dropna(subset=[target] + predictors)
        if len(test) != len(SCHOOLS):
            raise ValueError(f"{label}: target {target_year} has {len(test)} schools, expected {len(SCHOOLS)}")
        for model, model_features in [("benchmark", [own]), ("challenger", predictors)]:
            x, y = design(train, *model_features), train[target].to_numpy(float)
            if len(train) <= x.shape[1]:
                raise ValueError(f"{label}: insufficient training rows for {target_year}")
            beta = np.linalg.lstsq(x, y, rcond=None)[0]
            fitted = x @ beta
            errors = y - fitted
            q80 = np.quantile(errors, [0.1, 0.9])
            q95 = np.quantile(errors, [0.025, 0.975])
            predicted = design(test, *model_features) @ beta
            for school, actual, forecast in zip(test.school, test[target], predicted):
                result = {"exercise": label, "target_year": target_year, "school": school,
                          "model": model, "actual": float(actual), "forecast": float(forecast),
                          "train_n": len(train)}
                if target == "win_next":
                    result.update(lo80=float(max(0, forecast + q80[0])),
                                  hi80=float(min(1, forecast + q80[1])),
                                  lo95=float(max(0, forecast + q95[0])),
                                  hi95=float(min(1, forecast + q95[1])))
                rows.append(result)
    return pd.DataFrame(rows)


def metrics(frame):
    """Summarize forecast accuracy for the selected held-out rows."""
    result = {}
    for model, group in frame.groupby("model"):
        actual, predicted = group.actual.to_numpy(), group.forecast.to_numpy()
        m = {"n": len(group), "rmse": root_mean_square(actual, predicted),
             "mae": float(np.mean(np.abs(actual - predicted)))}
        if "lo80" in group and group.lo80.notna().all():
            m.update(coverage80=float(np.mean((group.actual >= group.lo80) & (group.actual <= group.hi80))),
                     coverage95=float(np.mean((group.actual >= group.lo95) & (group.actual <= group.hi95))))
        result[model] = m
    result["rmse_improvement_percent"] = 100 * (result["benchmark"]["rmse"] - result["challenger"]["rmse"]) / result["benchmark"]["rmse"]
    return result


def fit_diagnostics(panel, through_season):
    """Calculate model-fit and residual checks through the specified season."""
    sample = panel[panel.season.between(2013, through_season)].dropna(subset=["win_next", "log_spending"])
    out = {}
    for model, features in [("benchmark", ["win_pct"]), ("challenger", ["win_pct", "log_spending"])]:
        x, y = design(sample, *features), sample.win_next.to_numpy(float)
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        errors = y - x @ beta
        n, k = x.shape
        sse = errors @ errors
        f = sample[["school", "season"]].copy()
        f["residual"] = errors
        f = f.sort_values(["school", "season"])
        f["lag"] = f.groupby("school").residual.shift(1)
        f["diff"] = f.groupby("school").residual.diff()
        lagged = f.dropna(subset=["lag"])
        out[model] = {"n": n, "parameters": k,
                      "aic": float(n * (np.log(2 * np.pi) + 1 + np.log(sse / n)) + 2 * k),
                      "bic": float(n * (np.log(2 * np.pi) + 1 + np.log(sse / n)) + k * np.log(n)),
                      "in_sample_rmse": root_mean_square(y, x @ beta),
                      "pooled_within_school_lag1_residual_corr": float(np.corrcoef(lagged.residual, lagged.lag)[0, 1]),
                      "within_school_durbin_watson": float(np.sum(f["diff"].dropna() ** 2) / sse)}
    return out


def annual_summary(panel):
    """Descriptive trend only; CPI deflation is not used as a forecast feature."""
    cpi = pd.read_csv(ROOT / "raw" / "CPIAUCSL_2013_2025.csv")
    cpi["date"] = pd.to_datetime(cpi.iloc[:, 0])
    cpi["index"] = pd.to_numeric(cpi.iloc[:, 1], errors="coerce")
    cpi["year"] = cpi.date.dt.year
    annual_cpi = cpi.groupby("year").agg(cpi=("index", "mean"), cpi_months=("index", "count")).reset_index()
    if annual_cpi.loc[annual_cpi.year.eq(2025), "cpi_months"].item() != 11:
        raise ValueError("Expected eleven 2025 CPI observations; inspect source revision")
    cpi2025 = annual_cpi.loc[annual_cpi.year.eq(2025), "cpi"].item()
    annual_cpi = annual_cpi.rename(columns={"year": "fiscal_year"})
    frame = panel.merge(annual_cpi, left_on="fiscal_year", right_on="fiscal_year", validate="many_to_one")
    frame["real_spending_2025"] = frame.spending * cpi2025 / frame.cpi
    summary = frame.groupby(["season", "fiscal_year"]).agg(
        schools=("school", "nunique"), mean_nominal_spending=("spending", "mean"),
        mean_real_spending_2025=("real_spending_2025", "mean"),
        mean_win_pct=("win_pct", "mean"), cpi_months=("cpi_months", "first")
    ).reset_index()
    if not (summary.schools == len(SCHOOLS)).all():
        raise ValueError("Annual descriptive trend is not balanced")
    return summary


def dickey_fuller_style(values):
    """Intercept and lagged level, zero lagged changes; illustrative only."""
    x = np.asarray(values, float)
    change = np.diff(x)
    regressors = np.column_stack([np.ones(len(change)), x[:-1]])
    beta = np.linalg.lstsq(regressors, change, rcond=None)[0]
    errors = change - regressors @ beta
    variance = (errors @ errors) / (len(change) - 2)
    standard_error = np.sqrt(variance * np.linalg.inv(regressors.T @ regressors)[1, 1])
    return float(beta[1] / standard_error)


def unit_root_screen(annual):
    """Run descriptive unit-root screens on aggregate annual means."""
    length = len(annual)
    out = {}
    for label, series in [("log_mean_real_spending", np.log(annual.mean_real_spending_2025)),
                          ("mean_win_pct", annual.mean_win_pct)]:
        statistic = dickey_fuller_style(series)
        out[label] = {"n_years": length, "df_intercept_zero_lags_t": statistic}
    out["caution"] = "Descriptive zero-lag Dickey-Fuller t statistics on a short aggregate series; no p value, rejection decision, or panel stationarity claim is made."
    return out


def spending_win_correlations(panel):
    """Compare between-school and within-school spending–wins correlations."""
    school_means = panel.groupby("school")[["log_spending", "win_pct"]].mean()
    means = panel[["school", "log_spending", "win_pct"]].merge(
        school_means, left_on="school", right_index=True, suffixes=("", "_school_mean"), validate="many_to_one")
    return {"between_school_means": float(school_means.log_spending.corr(school_means.win_pct)),
            "within_school_demeaned": float((means.log_spending - means.log_spending_school_mean).corr(
                means.win_pct - means.win_pct_school_mean)),
            "note": "Contemporaneous descriptive correlations; neither is a causal effect."}


def main():
    """Rebuild the matched panel, forecasts, and summary results."""
    panel = make_panel()
    panel.to_csv(ROOT / "panel.csv", index=False)
    annual = annual_summary(panel)
    annual.to_csv(ROOT / "annual_summary.csv", index=False)
    main_score = score(panel, "wins_level", "win_next", "win_pct", "log_spending")
    growth_score = score(panel, "wins_spending_growth", "win_next", "win_pct", "log_spending_growth")
    reverse_score = score(panel, "spending_reverse", "log_spending_next", "log_spending", "win_pct", last_target=2024)
    forecasts = pd.concat([main_score, growth_score, reverse_score], ignore_index=True)
    forecasts.to_csv(ROOT / "heldout_forecasts.csv", index=False)
    result = {"design": {"schools": len(SCHOOLS), "finance_fiscal_years": [2014, 2025],
                         "win_target_years": [2018, 2025], "win_holdouts": len(main_score) // 2,
                         "financial_vintages_verified": False},
              "wins_level": {"all_2018_2025": metrics(main_score),
                             "original_2018_2022": metrics(main_score[main_score.target_year.le(2022)]),
                             "new_2023_2025": metrics(main_score[main_score.target_year.ge(2023)]),
                             "by_year": {str(y): metrics(g) for y, g in main_score.groupby("target_year")}},
              "wins_spending_growth": metrics(growth_score),
              "spending_reverse": metrics(reverse_score),
              "descriptive_trend": {
                  "first_season": int(annual.season.min()), "last_season": int(annual.season.max()),
                  "real_spending_growth_first_to_last_percent": float(100 * (annual.mean_real_spending_2025.iloc[-1] / annual.mean_real_spending_2025.iloc[0] - 1)),
                  "first_mean_win_pct": float(annual.mean_win_pct.iloc[0]),
                  "last_mean_win_pct": float(annual.mean_win_pct.iloc[-1]),
                  "cpi_note": "FRED CPIAUCSL annual means; 2025 has 11 months because October is missing."},
              "aggregate_unit_root_screen": unit_root_screen(annual),
              "spending_win_correlations": spending_win_correlations(panel),
              "initial_training_diagnostics_through_2016": fit_diagnostics(panel, 2016),
              "full_sample_diagnostics_through_2024_post_evaluation": fit_diagnostics(panel, 2024)}
    (ROOT / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
