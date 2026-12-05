"""Compare direct-source CFBD features on the original 416 common holdouts."""

from pathlib import Path
import json

import numpy as np
import pandas as pd

from evaluate_waves import matrix, metric, paired_school_bootstrap

HERE = Path(__file__).resolve().parent
WAVES = [
    ("A0_history", ["win_pct"]),
    ("A1_spending", ["win_pct", "log_spending"]),
    ("A2_recruiting", ["win_pct", "log_spending", "cfbd_recruiting_points"]),
    ("A3_returning", ["win_pct", "log_spending", "cfbd_recruiting_points", "cfbd_returning_ppa_share"]),
    ("A4_prior_coach", ["win_pct", "log_spending", "cfbd_recruiting_points", "cfbd_returning_ppa_share", "prior_coach_tenure_years"]),
]


def main():
    """Evaluate forecast waves after adding archived CFBD features."""
    panel = pd.read_csv(HERE / "rich_panel_with_cfbd.csv")
    schools = sorted(panel.school.unique())
    required = sorted({feature for _, fields in WAVES for feature in fields} | {"win_next"})
    if panel[required].isna().any().any():
        raise ValueError("Missing feature in common CFBD panel")
    rows = []
    for target_year in range(2018, 2026):
        train = panel[panel.target_season.lt(target_year)]
        test = panel[panel.target_season.eq(target_year)]
        if len(test) != 52:
            raise ValueError(f"Missing schools in {target_year}")
        for wave, fields in WAVES:
            means = train[fields].mean()
            stds = train[fields].std(ddof=0).replace(0, 1)
            x = matrix(train, schools, fields, means, stds)
            xt = matrix(test, schools, fields, means, stds)
            beta = np.linalg.lstsq(x, train.win_next.to_numpy(float), rcond=None)[0]
            rows.extend({"school": school, "target_year": target_year, "wave": wave,
                         "actual": float(actual), "forecast": float(pred),
                         "train_n": len(train), "parameters": x.shape[1]}
                        for school, actual, pred in zip(test.school, test.win_next, xt @ beta))
    forecast = pd.DataFrame(rows)
    forecast.to_csv(HERE / "cfbd_wave_forecasts.csv", index=False)
    metrics = {wave: metric(forecast[forecast.wave.eq(wave)]) for wave, _ in WAVES}
    for i, (wave, _) in enumerate(WAVES):
        if i:
            prior = WAVES[i-1][0]
            metrics[wave]["improvement_vs_previous_pct"] = 100 * (metrics[prior]["rmse"] - metrics[wave]["rmse"]) / metrics[prior]["rmse"]
            metrics[wave]["improvement_95pct_school_bootstrap"] = paired_school_bootstrap(forecast, prior, wave)
        metrics[wave]["improvement_vs_history_pct"] = 100 * (metrics["A0_history"]["rmse"] - metrics[wave]["rmse"]) / metrics["A0_history"]["rmse"]
        if i:
            metrics[wave]["improvement_vs_history_95pct_school_bootstrap"] = paired_school_bootstrap(forecast, "A0_history", wave)
    by_year = forecast.groupby(["target_year", "wave"]).apply(metric, include_groups=False).reset_index(name="metrics")
    by_year = pd.concat([by_year.drop(columns="metrics"), pd.json_normalize(by_year.metrics)], axis=1)
    by_year.to_csv(HERE / "cfbd_wave_metrics_by_year.csv", index=False)
    result = {"design": {"holdouts": 416, "years": [2018, 2025], "schools": 52,
                         "wave_features": dict(WAVES), "historical_publication_vintages_verified": False},
              "full_period": metrics,
              "excluding_2020": {wave: metric(forecast[forecast.wave.eq(wave) & forecast.target_year.ne(2020)]) for wave, _ in WAVES}}
    (HERE / "cfbd_wave_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))

    # Official 247 team talent begins in 2015. Compare it on a separate,
    # explicitly shorter common training and holdout window.
    talent_fields = WAVES[-1][1] + ["cfbd_247_team_talent"]
    talent_rows = []
    for target_year in range(2019, 2026):
        train = panel[panel.target_season.between(2015, target_year - 1)]
        test = panel[panel.target_season.eq(target_year)]
        for wave, fields in [("T0_prior_coach", WAVES[-1][1]), ("T1_official_talent", talent_fields)]:
            if train[fields].isna().any().any() or test[fields].isna().any().any():
                raise ValueError("Official talent comparison has missing data")
            means = train[fields].mean()
            stds = train[fields].std(ddof=0).replace(0, 1)
            beta = np.linalg.lstsq(matrix(train, schools, fields, means, stds), train.win_next.to_numpy(float), rcond=None)[0]
            predicted = matrix(test, schools, fields, means, stds) @ beta
            talent_rows.extend({"school": school, "target_year": target_year, "wave": wave,
                                "actual": float(actual), "forecast": float(pred)}
                               for school, actual, pred in zip(test.school, test.win_next, predicted))
    talent_forecasts = pd.DataFrame(talent_rows)
    talent_forecasts.to_csv(HERE / "official_talent_sensitivity_forecasts.csv", index=False)
    talent_metrics = {wave: metric(talent_forecasts[talent_forecasts.wave.eq(wave)])
                      for wave in ["T0_prior_coach", "T1_official_talent"]}
    talent_metrics["T1_official_talent"]["improvement_vs_T0_pct"] = 100 * (talent_metrics["T0_prior_coach"]["rmse"] - talent_metrics["T1_official_talent"]["rmse"]) / talent_metrics["T0_prior_coach"]["rmse"]
    talent_metrics["T1_official_talent"]["improvement_95pct_school_bootstrap"] = paired_school_bootstrap(talent_forecasts, "T0_prior_coach", "T1_official_talent")
    (HERE / "official_talent_sensitivity_results.json").write_text(json.dumps({
        "design": {"holdouts": 364, "years": [2019, 2025], "training_starts": 2015,
                   "reason": "Official CFBD team talent has no 2014 observations."},
        "metrics": talent_metrics}, indent=2), encoding="utf-8")
    print("Official talent sensitivity:", json.dumps(talent_metrics, indent=2))


if __name__ == "__main__":
    main()
