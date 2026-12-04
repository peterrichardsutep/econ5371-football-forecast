"""Extract 52-school win records from archived ESPN standings JSON.

Inputs: raw/espn_standings_2022.json through _2025.json, the saved
analysis_2026-11-20 crosswalk, and its 2022 standings source snapshot.
Output: espn_school_records_2022_2025.csv and espn_record_audit.json.
No network request or API key is needed.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
OLDER = HERE.parent / "analysis_2026-11-20"
ESPN_NAME = {"North Carolina State": "NC State"}


def entries(node: dict):
    """Yield team entries from ESPN's nested conference standings tree."""
    yield from node.get("standings", {}).get("entries", [])
    for child in node.get("children", []):
        yield from entries(child)


def main() -> None:
    """Rebuild the saved extract and audit the overlapping 2022 records."""
    crosswalk = json.loads((OLDER / "crosswalk_results.json").read_text(encoding="utf-8"))
    schools = list(crosswalk["finance_crosswalk"])
    with (OLDER / "raw" / "standings.csv").open(newline="", encoding="utf-8-sig") as stream:
        old = list(csv.DictReader(stream))
    old_2022 = {row["school"]: row for row in old if row["year"] == "2022"}
    rows = []
    audit = {}

    for season in range(2022, 2026):
        url = ("https://site.api.espn.com/apis/v2/sports/football/"
               f"college-football/standings?season={season}")
        data = json.loads((HERE / "raw" / f"espn_standings_{season}.json").read_text(encoding="utf-8"))
        by_name = {}
        for entry in entries(data):
            team = entry["team"]
            name = team["location"]
            overall = next(item for item in entry.get("stats", []) if item["name"] == "overall")
            wins, losses = (int(value) for value in overall["summary"].split("-")[:2])
            if name in by_name and team["id"] != by_name[name]["team_id"]:
                raise ValueError(f"Conflicting ESPN team name: {name}")
            by_name[name] = {"team_id": team["id"], "wins": wins, "losses": losses}
        missing = sorted(school for school in schools if ESPN_NAME.get(school, school) not in by_name)
        if missing:
            raise ValueError(f"Season {season} missing schools: {missing}")
        for school in schools:
            record = by_name[ESPN_NAME.get(school, school)]
            rows.append({"season": season, "school": school, **record,
                         "win_pct": record["wins"] / (record["wins"] + record["losses"]),
                         "source_url": url})
        audit[season] = {"all_espn_teams": len(by_name), "matched_schools": len(schools)}

    disagreements = []
    percentage_disagreements = []
    for row in rows:
        if row["season"] != 2022:
            continue
        reference = old_2022[row["school"]]
        if row["wins"] != int(reference["wins"]) or row["losses"] != int(reference["losses"]):
            disagreements.append({"school": row["school"],
                                  "espn": [row["wins"], row["losses"]],
                                  "sports_reference": [int(reference["wins"]), int(reference["losses"])]})
        if round(row["win_pct"], 3) != float(reference["winning_pct"]):
            percentage_disagreements.append(row["school"])
    audit["2022_overlap_disagreements"] = disagreements
    audit["2022_rounded_win_pct_disagreements"] = percentage_disagreements

    target = HERE / "espn_school_records_2022_2025.csv"
    with target.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (HERE / "espn_record_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Extracted {len(rows)} school-season records; 2022 win/loss disagreements: {len(disagreements)}")


if __name__ == "__main__":
    main()
