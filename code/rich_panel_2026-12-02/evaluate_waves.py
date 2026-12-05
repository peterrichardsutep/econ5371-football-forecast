"""Expanding-window, school-fixed-effect forecast comparison on common holdouts.

Run after build_rich_panel.py. Later waves add predictors in a declared sequence.
This is exploratory retrospective forecast evaluation; historical data vintages
are not verified as available before every target season.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WAVES = [
    ("W0_history", ["win_pct"]),
    ("W1_spending", ["win_pct", "log_spending"]),
    ("W2_talent", ["win_pct", "log_spending", "log_talent_composite", "blue_chip_ratio"]),
    ("W3_returning", ["win_pct", "log_spending", "log_talent_composite", "blue_chip_ratio", "overall_returning"]),
    ("W4_schedule", ["win_pct", "log_spending", "log_talent_composite", "blue_chip_ratio", "overall_returning", "away_or_neutral_share", "opponent_prior_win_pct"]),
]


def matrix(frame, schools, features, means, stds):
    """Standardize predictors and add school indicators for model fitting."""
    dummies = pd.get_dummies(pd.Categorical(frame.school, categories=schools), dtype=float)
    dummies.index = frame.index
    continuous = (frame[features].astype(float) - means) / stds
    return np.column_stack([dummies.to_numpy(float), continuous.to_numpy(float)])


def metric(frame):
    """Calculate forecast error metrics for a matched comparison."""
    error = frame.actual.to_numpy(float) - frame.forecast.to_numpy(float)
    return {"n": len(frame), "rmse": float(np.sqrt(np.mean(error**2))),
            "mae": float(np.mean(np.abs(error))), "bias": float(np.mean(frame.forecast - frame.actual))}


def paired_school_bootstrap(forecasts, first, second, draws=10000):
    """Resample schools to assess paired forecast-error differences."""
    wide = forecasts.pivot(index=["school", "target_year"], columns="wave", values=["actual", "forecast"])
    schools = sorted(forecasts.school.unique())
    a = np.stack([wide.loc[school, ("actual", first)].to_numpy(float) for school in schools])
    p = np.stack([wide.loc[school, ("forecast", first)].to_numpy(float) for school in schools])
    q = np.stack([wide.loc[school, ("forecast", second)].to_numpy(float) for school in schools])
    rng = np.random.default_rng(5371)
    idx = rng.integers(0, len(schools), size=(draws, len(schools)))
    base = np.sqrt(np.mean((a[idx] - p[idx])**2, axis=(1, 2)))
    challenger = np.sqrt(np.mean((a[idx] - q[idx])**2, axis=(1, 2)))
    improvement = 100 * (base - challenger) / base
    return [float(v) for v in np.quantile(improvement, [0.025, 0.975])]


def main():
    """Evaluate successive feature waves using expanding-window forecasts."""
    panel = pd.read_csv(HERE / "rich_panel.csv")
    schools = sorted(panel.school.unique())
    needed = sorted({feature for _, features in WAVES for feature in features} | {"win_next"})
    if panel[needed].isna().any().any():
        raise ValueError("Common sample incomplete; inspect coverage before comparison")
    rows = []
    for target_year in range(2018, 2026):
        train = panel[panel.target_season.lt(target_year)]
        test = panel[panel.target_season.eq(target_year)]
        if len(test) != 52 or train.target_season.max() != target_year - 1:
            raise ValueError(f"Unexpected split for {target_year}")
        for wave, features in WAVES:
            means = train[features].mean()
            stds = train[features].std(ddof=0).replace(0, 1)
            x = matrix(train, schools, features, means, stds)
            xt = matrix(test, schools, features, means, stds)
            if len(train) <= x.shape[1]:
                raise ValueError("Too few training observations")
            beta = np.linalg.lstsq(x, train.win_next.to_numpy(float), rcond=None)[0]
            preds = xt @ beta
            rows.extend({"school": school, "target_year": target_year, "wave": wave,
                         "actual": float(actual), "forecast": float(pred),
                         "train_n": len(train), "parameters": x.shape[1]}
                        for school, actual, pred in zip(test.school, test.win_next, preds))
    forecasts = pd.DataFrame(rows)
    if len(forecasts) != 416 * len(WAVES):
        raise ValueError("Wrong heldout count")
    forecasts.to_csv(HERE / "wave_forecasts.csv", index=False)
    metrics = {wave: metric(forecasts[forecasts.wave.eq(wave)]) for wave, _ in WAVES}
    for i, (wave, _) in enumerate(WAVES):
        if i:
            prior = WAVES[i - 1][0]
            metrics[wave]["rmse_improvement_vs_previous_pct"] = 100 * (metrics[prior]["rmse"] - metrics[wave]["rmse"]) / metrics[prior]["rmse"]
            metrics[wave]["improvement_95pct_school_bootstrap"] = paired_school_bootstrap(forecasts, prior, wave)
        metrics[wave]["rmse_improvement_vs_history_pct"] = 100 * (metrics["W0_history"]["rmse"] - metrics[wave]["rmse"]) / metrics["W0_history"]["rmse"]
    by_year = forecasts.groupby(["target_year", "wave"]).apply(metric, include_groups=False).reset_index(name="metrics")
    by_year = pd.concat([by_year.drop(columns="metrics"), pd.json_normalize(by_year.metrics)], axis=1)
    by_year.to_csv(HERE / "wave_metrics_by_year.csv", index=False)
    sensitivity = {wave: metric(forecasts[forecasts.wave.eq(wave) & forecasts.target_year.ne(2020)]) for wave, _ in WAVES}
    result = {"design": {"holdout_years": [2018, 2025], "holdout_school_seasons": 416,
                         "schools": 52, "wave_features": dict(WAVES),
                         "forecast_vintage_verified": False,
                         "comparison": "common sample, same rolling origin, same 52 schools"},
              "full_period": metrics, "excluding_2020": sensitivity}
    (HERE / "wave_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
