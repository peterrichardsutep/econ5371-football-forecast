"""Check every archived raw file and recompute headline wave scores."""

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def sha256(path):
    """Calculate a source file's SHA-256 digest."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    """Verify archived inputs, panel construction, and reported results."""
    total = 0
    for ledger_name in ["SOURCE_FILES.csv", "CFBD_SOURCE_FILES.csv", "CFBD_EXTRA_SOURCE_FILES.csv"]:
        ledger = pd.read_csv(HERE / ledger_name)
        for row in ledger.itertuples(index=False):
            path = HERE / row.path
            assert path.is_file(), path
            assert path.stat().st_size == row.bytes, path
            assert sha256(path) == row.sha256, path
            total += 1
    assert total == 139
    panel = pd.read_csv(HERE / "rich_panel_with_cfbd.csv")
    assert len(panel) == 624 and panel.school.nunique() == 52
    assert not panel.duplicated(["school", "target_season"]).any()
    summary = {}
    for prefix, forecast_name, result_name, wave_col in [
        ("", "wave_forecasts.csv", "wave_results.json", "wave"),
        ("cfbd_", "cfbd_wave_forecasts.csv", "cfbd_wave_results.json", "wave"),
        ("extra_", "extra_wave_forecasts.csv", "extra_wave_results.json", "wave"),
        ("everything_", "everything_forecasts.csv", "everything_results.json", "wave"),
    ]:
        forecast = pd.read_csv(HERE / forecast_name)
        result = json.loads((HERE / result_name).read_text(encoding="utf-8"))
        for wave, metrics in result["full_period"].items():
            part = forecast[forecast[wave_col].eq(wave)]
            assert len(part) == 416
            rmse = float(np.sqrt(np.mean((part.actual - part.forecast) ** 2)))
            mae = float(np.mean(np.abs(part.actual - part.forecast)))
            assert abs(rmse - metrics["rmse"]) < 1e-12
            assert abs(mae - metrics["mae"]) < 1e-12
        summary[prefix + "waves"] = len(result["full_period"])
    baseline = json.loads((HERE.parent / "refresh_2026-11-23" / "results.json").read_text())
    old = baseline["wins_level"]["all_2018_2025"]["benchmark"]["rmse"]
    new = json.loads((HERE / "cfbd_wave_results.json").read_text())["full_period"]["A0_history"]["rmse"]
    assert abs(old - new) < 1e-12
    extra = pd.read_csv(HERE / "rich_panel_extra.csv")
    assert len(extra) == 624 and not extra.duplicated(["school", "target_season"]).any()
    assert not extra[["prior_offense_ppa", "prior_defense_ppa", "prior_sp_rating", "conference_changed"]].isna().any().any()
    assert abs(json.loads((HERE / "extra_wave_results.json").read_text())["full_period"]["E0_current"]["rmse"] - json.loads((HERE / "cfbd_wave_results.json").read_text())["full_period"]["A3_returning"]["rmse"]) < 1e-12
    everything = json.loads((HERE / "everything_results.json").read_text())
    assert abs(everything["full_period"]["B1_current"]["rmse"] - json.loads((HERE / "cfbd_wave_results.json").read_text())["full_period"]["A3_returning"]["rmse"]) < 1e-12
    sample = json.loads((HERE / "sample_competition_2025.json").read_text())
    assert sum(sample["conferences"].values()) == 52
    assert sample["games_between_two_sample_schools"] + sample["games_between_sample_and_outside_school"] == sample["unique_regular_season_games_involving_sample"]
    competition = pd.read_csv(HERE / "sample_competition_by_season.csv")
    assert competition.season.tolist() == list(range(2014, 2026))
    assert (competition.games_between_two_sample_schools + competition.games_between_sample_and_outside_school).gt(0).all()
    last = competition.iloc[-1]
    assert int(last.games_between_two_sample_schools) == sample["games_between_two_sample_schools"]
    assert int(last.games_between_sample_and_outside_school) == sample["games_between_sample_and_outside_school"]
    assert np.allclose(competition.outside_share_of_games_involving_sample, competition.games_between_sample_and_outside_school / (competition.games_between_two_sample_schools + competition.games_between_sample_and_outside_school))
    generated_tables = (HERE / "paper_result_tables.md").read_text(encoding="utf-8")
    paper = (HERE.parent.parent / "paper" / "paper.qmd").read_text(encoding="utf-8").replace("\\+", "+").replace("Add spending", "+ spending").replace("Add recruiting", "+ recruiting").replace("Add returning production", "+ returning production").replace("Add prior coach tenure", "+ prior coach tenure")
    table = ""
    table_1_aliases = {
        "Next-season win percentage": "Win %",
        "Next log-spending": "Log spending",
        "Last-season persistence": "Last-season persistence",
        "AR(1)": "AR(1) history",
        "AR(1) + spending": "AR(1) + spending",
        "Own spending history": "Panel own history",
        "History + prior winning": "Panel history + prior winning",
    }
    for line in generated_tables.splitlines():
        if line.startswith("## "):
            table = line
        if line.startswith("| ") and "---" not in line:
            if line in paper:
                continue
            if table.startswith("## Table 1."):
                cells = [cell.strip() for cell in line.strip("|").split("|")]
                if len(cells) == 5 and cells[0] != "Outcome":
                    cells[0] = table_1_aliases.get(cells[0], cells[0])
                    cells[1] = table_1_aliases.get(cells[1], cells[1])
                    restyled = "| " + " | ".join(cells) + " |"
                    assert restyled in paper, f"Generated Table 1 result missing from paper: {line}"
                    continue
            assert line in paper, f"Generated table row missing from paper: {line}"
    talent = pd.read_csv(HERE / "everything_talent_sensitivity_forecasts.csv")
    for wave, metrics in everything["talent_short_period"].items():
        part = talent[talent.wave.eq(wave)]
        assert len(part) == 364
        assert abs(float(np.sqrt(np.mean((part.actual - part.forecast) ** 2))) - metrics["rmse"]) < 1e-12
    receipt = {"status": "pass", "raw_files_hashed": total, "panel_rows": len(panel),
               "schools": int(panel.school.nunique()), "baseline_rmse_matches_original": True,
               **summary, "limits": "Checks file integrity, keys, and arithmetic; not original publications or historical source vintages."}
    (HERE / "VERIFICATION_RECEIPT.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
