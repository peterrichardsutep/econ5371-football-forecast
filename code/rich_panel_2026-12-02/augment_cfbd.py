"""Add direct CFBD API snapshots, retaining missing values and source identity."""

from pathlib import Path
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw" / "cfbd_api"
ALIASES = {"NC State": "North Carolina State"}


def family(name, years):
    """Read and combine yearly files from one archived CFBD feature family."""
    rows = []
    for year in years:
        path = RAW / name / f"{name}_{year}.json"
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, list):
            raise ValueError(f"Non-list API response in {path}")
        rows.extend(data)
    return pd.DataFrame(rows)


def school_name(value):
    """Normalize source school names for cross-source matching."""
    if isinstance(value, dict):
        value = value.get("school")
    return ALIASES.get(value, value)


def normalized(frame, year_col, fields, name="team"):
    """Standardize a yearly CFBD feature table for the panel join."""
    result = frame[[year_col, name] + fields].copy()
    result["school"] = result[name].map(school_name)
    result = result.drop(columns=name).rename(columns={year_col: "target_season"})
    if result.duplicated(["school", "target_season"]).any():
        raise ValueError("Duplicate CFBD school-season records")
    return result


def coaching_prior(through):
    """Summarize coaching information known before the target season."""
    frame = family("coach_seasons", range(2013, through + 1))
    frame["school"] = frame.team.map(school_name)
    frame["coach_id"] = frame.coach.map(lambda x: x.get("id"))
    frame["coach_name"] = frame.coach.map(lambda x: (x.get("firstName", "") + " " + x.get("lastName", "")).strip())
    frame = frame.sort_values(["school", "year", "games", "coach_id"], ascending=[True, True, False, True])
    dominant = frame.drop_duplicates(["school", "year"])[["school", "year", "coach_id", "coach_name", "games"]]
    dominant = dominant.sort_values(["school", "year"])
    dominant["prior_coach_tenure_years"] = 0
    for school, group in dominant.groupby("school"):
        prior_id, tenure = None, 0
        for idx, row in group.iterrows():
            tenure = tenure + 1 if row.coach_id == prior_id and prior_id is not None else 1
            dominant.loc[idx, "prior_coach_tenure_years"] = tenure
            prior_id = row.coach_id
    dominant["target_season"] = dominant.year + 1
    return dominant[["school", "target_season", "coach_id", "coach_name", "prior_coach_tenure_years"]].rename(
        columns={"coach_id": "prior_dominant_coach_id", "coach_name": "prior_dominant_coach_name"})


def main():
    """Add archived CFBD features to the matched school-year panel."""
    panel = pd.read_csv(HERE / "rich_panel.csv")
    recruiting = normalized(family("recruiting_teams", range(2014, 2026)), "year", ["rank", "points"])
    recruiting = recruiting.rename(columns={"rank": "cfbd_recruiting_rank", "points": "cfbd_recruiting_points"})
    returning = normalized(family("player_returning", range(2014, 2026)), "season",
                           ["percentPPA", "percentPassingPPA", "percentReceivingPPA", "percentRushingPPA", "usage"])
    returning = returning.rename(columns={"percentPPA": "cfbd_returning_ppa_share",
                                  "percentPassingPPA": "cfbd_returning_passing_ppa_share",
                                  "percentReceivingPPA": "cfbd_returning_receiving_ppa_share",
                                  "percentRushingPPA": "cfbd_returning_rushing_ppa_share",
                                  "usage": "cfbd_returning_usage"})
    talent = normalized(family("team_talent", range(2015, 2026)), "year", ["talent"])
    talent = talent.rename(columns={"talent": "cfbd_247_team_talent"})
    elo = normalized(family("preseason_elo", range(2014, 2026)), "year", ["elo"])
    elo = elo.rename(columns={"elo": "cfbd_preseason_elo"})
    coach = coaching_prior(2025)
    for frame in [recruiting, returning, talent, elo, coach]:
        panel = panel.merge(frame, on=["school", "target_season"], how="left", validate="one_to_one")
    if len(panel) != 624 or panel.duplicated(["school", "target_season"]).any():
        raise ValueError("Direct-source join altered panel grain")
    panel = panel.sort_values(["school", "target_season"])
    panel.to_csv(HERE / "rich_panel_with_cfbd.csv", index=False)
    fields = ["cfbd_recruiting_rank", "cfbd_recruiting_points", "cfbd_returning_ppa_share",
              "cfbd_247_team_talent", "cfbd_preseason_elo", "prior_coach_tenure_years"]
    coverage = panel.groupby("target_season")[fields].agg(lambda x: int(x.notna().sum()))
    coverage.to_csv(HERE / "CFBD_COVERAGE_BY_YEAR.csv")
    audit = {"rows": len(panel), "schools": panel.school.nunique(),
             "missing_by_field": {field: int(panel[field].isna().sum()) for field in fields},
             "yearly_coverage": {str(year): {field: int(coverage.loc[year, field]) for field in fields}
                                 for year in coverage.index},
             "note": "Current API retrieval is not a historical publication-vintage archive; missing is never filled with zero."}
    (HERE / "CFBD_JOIN_AUDIT.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
