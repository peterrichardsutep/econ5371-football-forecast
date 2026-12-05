"""Compare 1–3 win lags on a common sample, with and without spending.

The common sample begins with predictor season 2015 so that AR(1), AR(2),
and AR(3) have identical training and test school-years. Each test target
2018–2025 is fit using only earlier targets. Financial release dates remain
unverified, so forecasts using spending are retrospective comparisons.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SCHOOLS = sorted(pd.read_csv(ROOT / "panel.csv").school.unique())


def design(frame, features):
    """Build a school-effect design matrix for the requested predictors."""
    dummies = pd.get_dummies(pd.Categorical(frame.school, categories=SCHOOLS), dtype=float)
    dummies.index = frame.index
    return pd.concat([dummies, frame[features].astype(float)], axis=1).to_numpy(dtype=float)


def fit(train, features):
    """Fit the specified panel model on the training observations."""
    x = design(train, features)
    y = train.win_next.to_numpy(float)
    if len(y) <= x.shape[1]:
        raise ValueError(f"Too few observations: n={len(y)}, coefficients={x.shape[1]}")
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    residual = y - x @ beta
    sse = float(residual @ residual)
    n = len(y)
    k = x.shape[1] + 1  # Gaussian error variance is an additional parameter.
    if sse <= 0:
        raise ValueError("Nonpositive residual sum of squares")
    return beta, {"n": n, "k": k, "aic": n * np.log(sse / n) + 2 * k,
                  "bic": n * np.log(sse / n) + k * np.log(n),
                  "training_rmse": np.sqrt(sse / n)}


panel = pd.read_csv(ROOT / "panel.csv").sort_values(["school", "season"])
if len(SCHOOLS) != 52 or panel.duplicated(["school", "season"]).any():
    raise ValueError("Expected unique 52-school panel")
panel["win_lag_1"] = panel.groupby("school").win_pct.shift(1)
panel["win_lag_2"] = panel.groupby("school").win_pct.shift(2)
features_all = ["win_pct", "win_lag_1", "win_lag_2", "log_spending"]
rows = panel[panel.season.between(2015, 2024)].dropna(subset=["win_next"] + features_all)
if len(rows) != 52 * 10:
    raise ValueError(f"Expected 520 common-sample rows, found {len(rows)}")

fit_rows = []
predictions = []
for target_year in range(2018, 2026):
    train = rows[rows.season.le(target_year - 2)]
    test = rows[rows.season.eq(target_year - 1)]
    if len(test) != 52:
        raise ValueError(f"Incomplete target year {target_year}")
    for order in (1, 2, 3):
        ar = ["win_pct", "win_lag_1", "win_lag_2"][:order]
        for spending in (False, True):
            features = ar + (["log_spending"] if spending else [])
            beta, metrics = fit(train, features)
            predicted = design(test, features) @ beta
            label = f"AR{order}" + ("+spending" if spending else "")
            fit_rows.append({"target_year": target_year, "model": label,
                             "ar_order": order, "spending": spending, **metrics})
            for school, actual, forecast in zip(test.school, test.win_next, predicted):
                predictions.append({"target_year": target_year, "school": school,
                                    "model": label, "actual": actual, "forecast": forecast})

fits = pd.DataFrame(fit_rows)
pred = pd.DataFrame(predictions)
summary = pred.assign(sq_error=lambda d: (d.actual - d.forecast) ** 2,
                      abs_error=lambda d: abs(d.actual - d.forecast)).groupby("model").agg(
    holdouts=("actual", "size"), mse=("sq_error", "mean"), mae=("abs_error", "mean")
).reset_index()
summary["rmse"] = np.sqrt(summary.mse)
summary = summary.drop(columns="mse")
initial = fits[fits.target_year.eq(2018)][["model", "n", "k", "aic", "bic", "training_rmse"]]
summary = summary.merge(initial, on="model", validate="one_to_one")
summary = summary.sort_values(["bic", "rmse"])

# Operational comparison: every order uses all earlier years for which its
# required lags exist. Test outcomes remain the same 416 school-seasons.
full_predictions = []
for target_year in range(2018, 2026):
    test = rows[rows.season.eq(target_year - 1)]
    for order in (1, 2, 3):
        ar = ["win_pct", "win_lag_1", "win_lag_2"][:order]
        for spending in (False, True):
            features = ar + (["log_spending"] if spending else [])
            train = panel[panel.season.le(target_year - 2)].dropna(subset=["win_next"] + features)
            beta, _ = fit(train, features)
            predicted = design(test, features) @ beta
            label = f"AR{order}" + ("+spending" if spending else "")
            for school, actual, forecast in zip(test.school, test.win_next, predicted):
                full_predictions.append({"target_year": target_year, "school": school,
                                         "model": label, "actual": actual, "forecast": forecast,
                                         "training_n": len(train)})
full_pred = pd.DataFrame(full_predictions)
full_summary = full_pred.assign(sq_error=lambda d: (d.actual - d.forecast) ** 2,
                                abs_error=lambda d: abs(d.actual - d.forecast)).groupby("model").agg(
    holdouts=("actual", "size"), mse=("sq_error", "mean"), mae=("abs_error", "mean")
).reset_index()
full_summary["rmse"] = np.sqrt(full_summary.mse)
full_summary = full_summary.drop(columns="mse").sort_values("rmse")

# For each forecast origin, select the autoregressive order from training BIC
# using only models without spending. Score the selected order on that year's
# held-out schools, without peeking at the test outcomes.
choices = (fits[~fits.spending].sort_values(["target_year", "bic", "ar_order"])
           .drop_duplicates("target_year")[["target_year", "model", "aic", "bic"]])
chosen_predictions = full_pred.merge(choices[["target_year", "model"]],
                                on=["target_year", "model"], validate="many_to_one")
chosen_rmse = float(np.sqrt(np.mean((chosen_predictions.actual - chosen_predictions.forecast) ** 2)))
chosen_mae = float(np.mean(abs(chosen_predictions.actual - chosen_predictions.forecast)))

best_order = int(full_summary[~full_summary.model.str.contains("spending")].sort_values("rmse").iloc[0].model[2])

fits.to_csv(ROOT / "ar_lag_fits.csv", index=False)
pred.to_csv(ROOT / "ar_lag_heldout_forecasts.csv", index=False)
summary.to_csv(ROOT / "ar_lag_comparison.csv", index=False)
choices.to_csv(ROOT / "ar_lag_bic_choices.csv", index=False)
full_pred.to_csv(ROOT / "ar_lag_full_history_heldout_forecasts.csv", index=False)
full_summary.to_csv(ROOT / "ar_lag_full_history_comparison.csv", index=False)

print("Common-sample IC and holdouts:")
print(summary.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
print("Full-available-history held-out comparisons:")
print(full_summary.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
print("BIC no-spending selections by target year:")
print(choices.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
print(f"BIC-selected order holdout RMSE {chosen_rmse:.5f}, MAE {chosen_mae:.5f}")
print(f"Best fixed no-spending lag order by holdout RMSE: AR{best_order}")
