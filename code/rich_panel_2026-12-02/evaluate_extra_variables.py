"""Rebuild and test three extra forecast features from archived CFBD JSON.

All performance ratings belong to the completed season preceding the target.
Conference membership is recorded for the target season, but API vintage is not
verified, so its forecast is a retrospective sensitivity only.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from evaluate_waves import matrix, metric, paired_school_bootstrap

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw" / "cfbd_api"
ALIASES = {"NC State": "North Carolina State"}
BASE = ["win_pct", "log_spending", "cfbd_recruiting_points", "cfbd_returning_ppa_share"]
WAVES = [
    ("E0_current", BASE),
    ("E1_prior_ppa", BASE + ["prior_offense_ppa", "prior_defense_ppa"]),
    ("E2_prior_sp", BASE + ["prior_sp_rating"]),
    ("E3_ppa_conference", BASE + ["prior_offense_ppa", "prior_defense_ppa", "conference_changed"]),
]


def read(kind, year):
    """Load one archived feature file for a given year."""
    return json.loads((RAW / kind / f"{kind}_{year}.json").read_text(encoding="utf-8"))


def main():
    """Evaluate additional candidate predictors on held-out seasons."""
    panel = pd.read_csv(HERE / "rich_panel_with_cfbd.csv")
    ppa, sp, conferences = [], [], []
    for year in range(2013, 2025):
        for row in read("prior_ppa", year):
            ppa.append({"school": ALIASES.get(row["team"], row["team"]), "season": year,
                        "prior_offense_ppa": row["offense"]["overall"],
                        "prior_defense_ppa": row["defense"]["overall"]})
        for row in read("prior_sp", year):
            sp.append({"school": ALIASES.get(row["team"], row["team"]), "season": year,
                       "prior_sp_rating": row["rating"]})
    for year in range(2013, 2026):
        for row in read("fbs_teams", year):
            conferences.append({"team_id": row["id"], "year": year,
                                "conference": row["conference"]})
    ppa = pd.DataFrame(ppa)
    sp = pd.DataFrame(sp)
    conf = pd.DataFrame(conferences)
    for name, frame, key in [("PPA", ppa, ["school", "season"]),
                             ("SP", sp, ["school", "season"]),
                             ("conference", conf, ["team_id", "year"])]:
        if frame.duplicated(key).any():
            raise ValueError(f"Duplicate {name} key")
    panel = panel.merge(ppa, on=["school", "season"], how="left", validate="one_to_one")
    panel = panel.merge(sp, on=["school", "season"], how="left", validate="one_to_one")
    target = conf.rename(columns={"year": "target_season", "conference": "target_conference"})
    prior = conf.rename(columns={"year": "season", "conference": "prior_conference"})
    panel = panel.merge(target, on=["team_id", "target_season"], how="left", validate="many_to_one")
    panel = panel.merge(prior, on=["team_id", "season"], how="left", validate="many_to_one")
    panel["conference_changed"] = (panel.target_conference != panel.prior_conference).astype(int)
    fields = sorted({f for _, wave in WAVES for f in wave})
    missing = panel[fields + ["target_conference", "prior_conference"]].isna().sum()
    if missing.any():
        raise ValueError(f"Missing panel values:\n{missing[missing.gt(0)]}")
    if len(panel) != 624 or panel.duplicated(["school", "target_season"]).any():
        raise ValueError("Panel grain changed")
    panel.to_csv(HERE / "rich_panel_extra.csv", index=False)

    schools = sorted(panel.school.unique())
    rows = []
    for target_year in range(2018, 2026):
        train = panel[panel.target_season.lt(target_year)]
        test = panel[panel.target_season.eq(target_year)]
        if len(test) != 52:
            raise ValueError(f"Target year {target_year} has {len(test)} schools")
        for wave, features in WAVES:
            means = train[features].mean()
            stds = train[features].std(ddof=0).replace(0, 1)
            x = matrix(train, schools, features, means, stds)
            beta = np.linalg.lstsq(x, train.win_next.to_numpy(float), rcond=None)[0]
            forecasts = matrix(test, schools, features, means, stds) @ beta
            rows.extend({"school": school, "target_year": target_year, "wave": wave,
                         "actual": float(actual), "forecast": float(pred)}
                        for school, actual, pred in zip(test.school, test.win_next, forecasts))
    forecasts = pd.DataFrame(rows)
    forecasts.to_csv(HERE / "extra_wave_forecasts.csv", index=False)
    results = {wave: metric(forecasts[forecasts.wave.eq(wave)]) for wave, _ in WAVES}
    for wave, _ in WAVES[1:]:
        results[wave]["rmse_improvement_vs_E0_pct"] = 100 * (results["E0_current"]["rmse"] - results[wave]["rmse"]) / results["E0_current"]["rmse"]
        results[wave]["improvement_95pct_school_bootstrap"] = paired_school_bootstrap(forecasts, "E0_current", wave)
    by_year = forecasts.groupby(["target_year", "wave"]).apply(metric, include_groups=False).reset_index(name="metrics")
    by_year = pd.concat([by_year.drop(columns="metrics"), pd.json_normalize(by_year.metrics)], axis=1)
    by_year.to_csv(HERE / "extra_wave_metrics_by_year.csv", index=False)
    portal = []
    for year in range(2021, 2026):
        for row in read("transfer_portal", year):
            portal.append({"season": row["season"], "transfer_date": row["transferDate"],
                           "origin": row["origin"], "destination": row["destination"]})
    portal = pd.DataFrame(portal)
    portal["transfer_date"] = pd.to_datetime(portal.transfer_date, utc=True, errors="coerce")
    portal_audit = {
        "rows": len(portal),
        "missing_transfer_date": int(portal.transfer_date.isna().sum()),
        "missing_destination": int(portal.destination.isna().sum()),
        "season_counts": {str(k): int(v) for k, v in portal.groupby("season").size().items()},
        "transfer_date_after_season_august_1": int(sum(portal.transfer_date > pd.to_datetime(portal.season.astype(str) + "-08-01", utc=True))),
    }
    result = {"design": {"schools": 52, "holdouts_per_wave": 416,
                         "holdout_years": [2018, 2025], "wave_features": dict(WAVES),
                         "publication_vintages_verified": False,
                         "transfer_portal_used": False},
              "full_period": results, "transfer_portal_timing_audit": portal_audit}
    (HERE / "extra_wave_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
