"""Join fixed public source snapshots to the original 52-school forecast panel.

Run from any directory with: python build_rich_panel.py
The output is a retrospective research panel, not a claim of live preseason data.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW = HERE / "raw"
BASE = ROOT / "refresh_2026-11-23" / "panel.csv"
YEARS = range(2014, 2026)


def read_years(name, years=YEARS):
    """Load the archived annual files for the requested source family."""
    frames = []
    for year in years:
        path = RAW / name / f"{name}_{year}.parquet"
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_parquet(path)
        if not frame.season.eq(year).all():
            raise ValueError(f"Wrong season in {path}")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def team_crosswalk(schedules, schools):
    """Match source team identifiers to the panel's school names."""
    latest = schedules[schedules.season.eq(2025)]
    home = latest[["home_id", "home_team"]].rename(columns={"home_id": "team_id", "home_team": "source_name"})
    away = latest[["away_id", "away_team"]].rename(columns={"away_id": "team_id", "away_team": "source_name"})
    names = pd.concat([home, away], ignore_index=True).drop_duplicates()
    names["school"] = names.source_name.replace({"NC State": "North Carolina State"})
    names = names[names.school.isin(schools)].sort_values(["school", "source_name"])
    if len(names) != len(schools) or names.school.nunique() != len(schools) or names.team_id.nunique() != len(schools):
        raise ValueError("52-school crosswalk is not unique and complete")
    return names[["school", "team_id", "source_name"]]


def prior_year_records(schedules):
    """Build prior-season team records from the archived schedules."""
    prior = schedules[schedules.season_type.eq("regular") & schedules.completed.eq(True)].copy()
    prior = prior.dropna(subset=["home_points", "away_points"])
    if prior.game_id.duplicated().any():
        raise ValueError("Duplicate schedule game IDs")
    home = prior[["season", "home_id", "home_points", "away_points"]].rename(
        columns={"home_id": "team_id", "home_points": "for_points", "away_points": "against_points"})
    away = prior[["season", "away_id", "away_points", "home_points"]].rename(
        columns={"away_id": "team_id", "away_points": "for_points", "home_points": "against_points"})
    both = pd.concat([home, away], ignore_index=True)
    both["win"] = np.where(both.for_points > both.against_points, 1.0,
                           np.where(both.for_points == both.against_points, 0.5, 0.0))
    records = both.groupby(["team_id", "season"], as_index=False).agg(prior_win_pct=("win", "mean"), prior_games=("win", "size"))
    records["season"] += 1
    return records.rename(columns={"team_id": "opponent_id"})


def schedule_features(schedules, team_ids):
    """Calculate schedule-based features for matched schools and seasons."""
    games = schedules[schedules.season_type.eq("regular")].copy()
    home = games[["season", "home_id", "away_id", "neutral_site", "away_division"]].rename(
        columns={"home_id": "team_id", "away_id": "opponent_id", "away_division": "opponent_division"})
    home["away_game"] = 0
    away = games[["season", "away_id", "home_id", "neutral_site", "home_division"]].rename(
        columns={"away_id": "team_id", "home_id": "opponent_id", "home_division": "opponent_division"})
    away["away_game"] = 1
    team_games = pd.concat([home, away], ignore_index=True)
    team_games = team_games[team_games.team_id.isin(team_ids)]
    team_games["away_or_neutral"] = (team_games.away_game.eq(1) | team_games.neutral_site.fillna(False)).astype(int)
    team_games["fbs_opponent"] = team_games.opponent_division.eq("fbs").astype(int)
    records = prior_year_records(schedules)
    team_games = team_games.merge(records[["opponent_id", "season", "prior_win_pct"]],
                                  on=["opponent_id", "season"], how="left", validate="many_to_one")
    features = team_games.groupby(["team_id", "season"], as_index=False).agg(
        scheduled_regular_games=("opponent_id", "size"),
        away_or_neutral_share=("away_or_neutral", "mean"),
        fbs_opponent_share=("fbs_opponent", "mean"),
        opponent_prior_win_pct=("prior_win_pct", "mean"),
        opponents_with_prior_record=("prior_win_pct", "count"),
    )
    features["opponent_prior_record_coverage"] = features.opponents_with_prior_record / features.scheduled_regular_games
    return features


def main():
    """Assemble and validate the enriched school-year feature panel."""
    base = pd.read_csv(BASE)
    if base.duplicated(["school", "season"]).any():
        raise ValueError("Duplicate baseline school-season keys")
    schools = set(base.school)
    if len(schools) != 52 or len(base) != 624:
        raise ValueError("Baseline size changed; audit before rebuilding")
    schedules = read_years("cfb_schedules", range(2013, 2026))
    crosswalk = team_crosswalk(schedules, schools)
    crosswalk.to_csv(HERE / "SCHOOL_CROSSWALK.csv", index=False)
    talent = read_years("cfb_team_talent")
    returning = read_years("cfb_returning_production")
    for name, frame in [("talent", talent), ("returning", returning)]:
        if frame.duplicated(["team_id", "season"]).any():
            raise ValueError(f"Duplicate {name} team-season keys")
    target = base.merge(crosswalk, on="school", how="left", validate="many_to_one")
    target["target_season"] = target.season + 1
    target = target.merge(talent[["team_id", "season", "talent_composite", "talent_rank", "blue_chip_ratio", "n_recruits"]]
                          .rename(columns={"season": "target_season"}),
                          on=["team_id", "target_season"], how="left", validate="many_to_one")
    target = target.merge(returning[["team_id", "season", "off_returning", "def_returning", "overall_returning", "n_returning", "is_estimated"]]
                          .rename(columns={"season": "target_season"}),
                          on=["team_id", "target_season"], how="left", validate="many_to_one")
    schedule = schedule_features(schedules, set(crosswalk.team_id))
    target = target.merge(schedule.rename(columns={"season": "target_season"}),
                          on=["team_id", "target_season"], how="left", validate="many_to_one")
    if len(target) != len(base) or target.duplicated(["school", "target_season"]).any():
        raise ValueError("Rich panel has lost or duplicated baseline rows")
    target["log_talent_composite"] = np.log1p(target.talent_composite)
    target = target.sort_values(["school", "target_season"])
    target.to_csv(HERE / "rich_panel.csv", index=False)
    fields = ["talent_composite", "blue_chip_ratio", "off_returning", "def_returning",
              "overall_returning", "scheduled_regular_games", "away_or_neutral_share",
              "fbs_opponent_share", "opponent_prior_win_pct"]
    audit = target.groupby("target_season")[fields].agg(lambda x: int(x.notna().sum()))
    audit.to_csv(HERE / "COVERAGE_BY_YEAR.csv")
    summary = {"rows": len(target), "schools": len(schools), "target_seasons": [min(YEARS), max(YEARS)],
               "duplicate_keys": int(target.duplicated(["school", "target_season"]).sum()),
               "missing_by_field": {field: int(target[field].isna().sum()) for field in fields},
               "schedule_note": "Compiled final schedule, not verified preseason schedule vintage; no target-season scores used as features.",
               "returning_note": "Reconstructed by source from previous-year ESPN player box; historical publication vintages not verified."}
    (HERE / "PANEL_AUDIT.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
