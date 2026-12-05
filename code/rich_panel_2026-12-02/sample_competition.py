"""Describe sample conferences and scheduled opponents.

Inputs: rich_panel_extra.csv, archived CFBD 2025 FBS teams JSON, and pinned
SportsDataverse 2025 schedule Parquet. Output: sample_competition_2025.json.
The resulting counts describe the sample; they are not model inputs.
"""
from pathlib import Path
import json

import pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    """Summarize opponents and within-sample football matchups."""
    panel = pd.read_csv(HERE / "rich_panel_extra.csv")
    school_ids = set(panel.team_id.unique())
    if len(school_ids) != 52:
        raise ValueError("Expected 52 unique school IDs")
    teams = json.loads((HERE / "raw/cfbd_api/fbs_teams/fbs_teams_2025.json").read_text(encoding="utf-8"))
    selected = [row for row in teams if row["id"] in school_ids]
    if len(selected) != 52:
        raise ValueError("Conference join does not cover sample")
    conference_counts = pd.Series([row["conference"] for row in selected]).value_counts().to_dict()

    schedule = pd.read_parquet(HERE / "raw/cfb_schedules/cfb_schedules_2025.parquet")
    regular = schedule[schedule.season_type.eq("regular")]
    involving = regular[regular.home_id.isin(school_ids) | regular.away_id.isin(school_ids)]
    if involving.game_id.duplicated().any():
        raise ValueError("Duplicate 2025 game IDs")
    both = involving.home_id.isin(school_ids) & involving.away_id.isin(school_ids)
    result = {
        "season": 2025,
        "sample_schools": len(school_ids),
        "conferences": conference_counts,
        "unique_regular_season_games_involving_sample": len(involving),
        "games_between_two_sample_schools": int(both.sum()),
        "games_between_sample_and_outside_school": int((~both).sum()),
        "source_note": "Current retrieved team membership and final compiled schedule; descriptive only.",
    }
    (HERE / "sample_competition_2025.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))

    yearly = []
    for season in range(2014, 2026):
        schedule = pd.read_parquet(HERE / f"raw/cfb_schedules/cfb_schedules_{season}.parquet")
        regular = schedule[schedule.season_type.eq("regular")]
        involving = regular[regular.home_id.isin(school_ids) | regular.away_id.isin(school_ids)]
        if involving.game_id.duplicated().any():
            raise ValueError(f"Duplicate {season} game IDs")
        both = involving.home_id.isin(school_ids) & involving.away_id.isin(school_ids)
        internal = int(both.sum())
        external = int((~both).sum())
        yearly.append({
            "season": season,
            "games_between_two_sample_schools": internal,
            "games_between_sample_and_outside_school": external,
            "outside_share_of_games_involving_sample": external / (internal + external),
        })
    pd.DataFrame(yearly).to_csv(HERE / "sample_competition_by_season.csv", index=False)
    print(pd.DataFrame(yearly).to_string(index=False))


if __name__ == "__main__":
    main()
