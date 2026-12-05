"""Matched retrospective test of combined candidate predictor blocks.

The full-period comparison excludes official 247 talent (missing 2014) and
transfer destinations (publication timing unknown). Talent is a separate
2019-25 matched-window sensitivity; no model is selected on these holdouts.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from evaluate_waves import matrix, metric, paired_school_bootstrap

HERE = Path(__file__).resolve().parent
BASE = ["win_pct", "log_spending", "cfbd_recruiting_points", "cfbd_returning_ppa_share"]
DIRECT_ALL = BASE + ["prior_coach_tenure_years", "prior_offense_ppa", "prior_defense_ppa",
                     "prior_sp_rating", "conference_changed"]
PUBLIC_ALL = DIRECT_ALL + ["log_talent_composite", "blue_chip_ratio", "overall_returning",
                           "away_or_neutral_share", "opponent_prior_win_pct"]
WAVES = [("B0_history", ["win_pct"]), ("B1_current", BASE),
         ("B2_all_direct", DIRECT_ALL), ("B3_all_complete", PUBLIC_ALL)]


def predict(panel, years, waves, training_start=2014):
    """Generate held-out predictions for each requested feature wave."""
    schools = sorted(panel.school.unique())
    rows = []
    diagnostics = []
    for year in years:
        train = panel[panel.target_season.between(training_start, year - 1)]
        test = panel[panel.target_season.eq(year)]
        if len(test) != 52:
            raise ValueError(f"Unexpected school count for {year}")
        for wave, features in waves:
            if train[features].isna().any().any() or test[features].isna().any().any():
                raise ValueError(f"Missing values for {wave} in {year}")
            means = train[features].mean()
            stds = train[features].std(ddof=0).replace(0, 1)
            x = matrix(train, schools, features, means, stds)
            xt = matrix(test, schools, features, means, stds)
            diagnostics.append({"target_year": year, "wave": wave, "training_rows": len(train),
                                "parameters": x.shape[1], "matrix_rank": int(np.linalg.matrix_rank(x))})
            beta = np.linalg.lstsq(x, train.win_next.to_numpy(float), rcond=None)[0]
            rows.extend({"school": school, "target_year": year, "wave": wave,
                         "actual": float(actual), "forecast": float(pred)}
                        for school, actual, pred in zip(test.school, test.win_next, xt @ beta))
    return pd.DataFrame(rows), diagnostics


def summarize(forecasts, waves, reference):
    """Compare forecast errors against the reference model."""
    result = {wave: metric(forecasts[forecasts.wave.eq(wave)]) for wave, _ in waves}
    for wave, _ in waves:
        if wave != reference:
            result[wave]["rmse_improvement_vs_reference_pct"] = 100 * (result[reference]["rmse"] - result[wave]["rmse"]) / result[reference]["rmse"]
            result[wave]["improvement_95pct_school_bootstrap"] = paired_school_bootstrap(forecasts, reference, wave)
    return result


def main():
    """Evaluate the combined feature specification on matched holdouts."""
    panel = pd.read_csv(HERE / "rich_panel_extra.csv")
    full, diag = predict(panel, range(2018, 2026), WAVES)
    full.to_csv(HERE / "everything_forecasts.csv", index=False)
    pd.DataFrame(diag).to_csv(HERE / "everything_design_diagnostics.csv", index=False)
    if any(d["parameters"] != d["matrix_rank"] for d in diag):
        raise ValueError("Exact linear dependence in combined design")
    by_year = full.groupby(["target_year", "wave"]).apply(metric, include_groups=False).reset_index(name="metrics")
    pd.concat([by_year.drop(columns="metrics"), pd.json_normalize(by_year.metrics)], axis=1).to_csv(HERE / "everything_metrics_by_year.csv", index=False)
    # With training beginning in 2015, conference change is zero until 2024;
    # omit that constant field from both sides of the matched talent test.
    talent_base = [f for f in PUBLIC_ALL if f != "conference_changed"]
    talent_waves = [("T0_all_except_conference", talent_base),
                    ("T1_plus_official_talent", talent_base + ["cfbd_247_team_talent"])]
    talent, talent_diag = predict(panel, range(2019, 2026), talent_waves, training_start=2015)
    if any(d["parameters"] != d["matrix_rank"] for d in talent_diag):
        raise ValueError("Exact linear dependence in talent design")
    talent.to_csv(HERE / "everything_talent_sensitivity_forecasts.csv", index=False)
    result = {
        "design": {"schools": 52, "full_holdouts": 416, "full_years": [2018, 2025],
                   "full_features": dict(WAVES), "official_talent_comparison_years": [2019, 2025],
                   "official_talent_training_starts": 2015,
                   "official_talent_features": dict(talent_waves),
                   "excluded": ["transfer destinations without known-as-of dates",
                                "official talent from full-period comparison (2014 missing)"],
                   "historical_publication_vintages_verified": False},
        "full_period": summarize(full, WAVES, "B1_current"),
        "talent_short_period": summarize(talent, talent_waves, "T0_all_except_conference"),
        "rank_diagnostics": {"full_min_training_rows": min(d["training_rows"] for d in diag),
                             "full_max_parameters": max(d["parameters"] for d in diag),
                             "all_designs_full_rank": True},
    }
    (HERE / "everything_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
