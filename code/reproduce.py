"""Rebuild the ECON 5371 research outputs from saved local source snapshots.

Inputs: data/raw source snapshots, code/<stage> scripts, requirements.txt.
Outputs: research working outputs, data/clean, output tables and figures.
Optional flags render the paper PDF and Quarto dashboard.
Copy this file to code/reproduce.py in the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research"

STAGES = (
    ("refresh_2026-11-23", "extract_espn_snapshots.py", ()),
    ("refresh_2026-11-23", "normalize_knight_finance.py",
     ("raw/Knight_Custom_Reporting_Total_Football_Spending_FY2014_FY2025.xlsx",)),
    ("refresh_2026-11-23", "rebuild_updated_forecast.py", ()),
    ("refresh_2026-11-23", "inflation_sensitivity.py", ()),
    ("refresh_2026-11-23", "compare_ar_lags.py", ()),
    ("refresh_2026-11-23", "summarize_athletics_expenses.py", ()),
    ("diagnostics_2026-12-02", "run_diagnostics.py", ()),
    ("rich_panel_2026-12-02", "build_rich_panel.py", ()),
    ("rich_panel_2026-12-02", "augment_cfbd.py", ()),
    ("rich_panel_2026-12-02", "evaluate_waves.py", ()),
    ("rich_panel_2026-12-02", "evaluate_cfbd_waves.py", ()),
    ("rich_panel_2026-12-02", "evaluate_extra_variables.py", ()),
    ("rich_panel_2026-12-02", "evaluate_everything.py", ()),
    ("rich_panel_2026-12-02", "sample_competition.py", ()),
    ("rich_panel_2026-12-02", "make_figures.py", ()),
    ("rich_panel_2026-12-02", "build_paper_tables.py", ()),
    ("rich_panel_2026-12-02", "verify_rich.py", ()),
    ("time_series_spending_2026-12-04", "compare_spending_forecasts.py", ()),
)

RAW_MIRRORS = (
    ("legacy_compiled", "analysis_2026-11-20"),
    ("knight_espn_cpi", "refresh_2026-11-23"),
    ("football_features", "rich_panel_2026-12-02"),
)

CLEAN = (
    ("refresh_2026-11-23", "finance_normalized.csv"),
    ("refresh_2026-11-23", "espn_school_records_2022_2025.csv"),
    ("refresh_2026-11-23", "panel.csv"),
    ("refresh_2026-11-23", "annual_summary.csv"),
    ("rich_panel_2026-12-02", "rich_panel.csv"),
    ("rich_panel_2026-12-02", "rich_panel_with_cfbd.csv"),
    ("rich_panel_2026-12-02", "rich_panel_extra.csv"),
)


def sha(path: Path) -> str:
    """Return a file hash for detecting changed source snapshots."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sync_raw() -> None:
    """Stage exact local raw copies under the older scripts' relative paths."""
    for raw_name, stage in RAW_MIRRORS:
        source = ROOT / "data/raw" / raw_name
        if not source.is_dir():
            raise FileNotFoundError(f"Missing local raw data folder: {source}")
        files = [path for path in source.rglob("*") if path.is_file()]
        if not files:
            raise RuntimeError(f"Raw data folder has no files: {source}")
        for path in files:
            target = RESEARCH / stage / "raw" / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and sha(path) != sha(target):
                raise RuntimeError(f"Raw source conflict: {target}")
            if not target.exists():
                shutil.copy2(path, target)

def sync_metadata() -> None:
    """Stage the archived school crosswalk and raw-file hash ledgers."""
    fixtures = [
        ("legacy_compiled/crosswalk_results.json", "analysis_2026-11-20/crosswalk_results.json"),
        *[(f"football_features/{name}", f"rich_panel_2026-12-02/{name}")
          for name in ("SOURCE_FILES.csv", "CFBD_SOURCE_FILES.csv", "CFBD_EXTRA_SOURCE_FILES.csv")],
    ]
    for raw_name, working_name in fixtures:
        source = ROOT / "data/raw" / raw_name
        target = RESEARCH / working_name
        if not source.is_file():
            raise FileNotFoundError(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and sha(source) != sha(target):
            raise RuntimeError(f"Metadata conflict: {target}")
        if not target.exists():
            shutil.copy2(source, target)

def sync_code() -> None:
    """Use code/ as the editable source and research/ as its execution location."""
    for stage_dir in (ROOT / "code").iterdir():
        if not stage_dir.is_dir():
            continue
        for path in stage_dir.rglob("*"):
            if path.is_file() and path.suffix.lower() in {".py", ".ps1"}:
                target = RESEARCH / stage_dir.name / path.relative_to(stage_dir)
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists() or sha(path) != sha(target):
                    shutil.copy2(path, target)


def run_stages() -> None:
    """Execute source preparation, forecasts, diagnostics, and verification in order."""
    for stage, script, arguments in STAGES:
        folder = RESEARCH / stage
        print(f"Running {stage}/{script}", flush=True)
        subprocess.run([sys.executable, str(folder / script), *arguments],
                       cwd=folder, check=True)


def copy_outputs() -> None:
    """Publish regenerated clean inputs, tables, and figures to rubric folders."""
    clean = ROOT / "data/clean"
    clean.mkdir(parents=True, exist_ok=True)
    for stage, name in CLEAN:
        shutil.copy2(RESEARCH / stage / name, clean / name)
    figures = ROOT / "output/figures"
    figures.mkdir(parents=True, exist_ok=True)
    for stage in ("diagnostics_2026-12-02", "rich_panel_2026-12-02"):
        for path in (RESEARCH / stage / "figures").glob("*"):
            if path.is_file():
                shutil.copy2(path, figures / f"{stage}_{path.name}")
    paper_figures = ROOT / "paper/figures"
    paper_figures.mkdir(parents=True, exist_ok=True)
    for path in (RESEARCH / "diagnostics_2026-12-02/figures").glob("*.png"):
        shutil.copy2(path, paper_figures / path.name)
    rich_figure = RESEARCH / "rich_panel_2026-12-02/figures/figure_1_forecast_waves.png"
    shutil.copy2(rich_figure, paper_figures / rich_figure.name)
    tables = ROOT / "output/tables"
    tables.mkdir(parents=True, exist_ok=True)
    for pattern in ("paper_table_*.csv", "appendix_table_*.csv"):
        for path in (RESEARCH / "rich_panel_2026-12-02").glob(pattern):
            shutil.copy2(path, tables / path.name)
    for name in ("spending_scores.csv", "spending_arima_matched_scores.csv"):
        shutil.copy2(RESEARCH / "time_series_spending_2026-12-04" / name, tables / name)
    for name in ("aggregate_stationarity_screens.csv", "interval_coverage.csv",
                 "within_school_residual_autocorrelation.csv"):
        shutil.copy2(RESEARCH / "diagnostics_2026-12-02" / name, tables / name)


def write_receipt() -> None:
    """Record machine-readable evidence of the completed local rebuild."""
    baseline = json.loads((RESEARCH / "refresh_2026-11-23/results.json").read_text(encoding="utf-8"))
    rich = json.loads((RESEARCH / "rich_panel_2026-12-02/VERIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
    if rich.get("status") != "pass":
        raise RuntimeError("The rich-panel verifier did not pass")
    receipt = {
        "status": "pass",
        "python_version": sys.version.split()[0],
        "schools": rich["schools"],
        "panel_rows": rich["panel_rows"],
        "raw_feature_files_hashed": rich["raw_files_hashed"],
        "win_history_rmse": baseline["wins_level"]["all_2018_2025"]["benchmark"]["rmse"],
        "win_plus_spending_rmse": baseline["wins_level"]["all_2018_2025"]["challenger"]["rmse"],
        "spending_scores_file": "research/time_series_spending_2026-12-04/spending_scores.csv",
        "limits": "Archived-source retrospective replication; not a historical real-time-vintage audit.",
    }
    location = ROOT / "docs/LOCAL_REPLICATION_RECEIPT.json"
    location.parent.mkdir(parents=True, exist_ok=True)
    location.write_text(json.dumps(receipt, indent=2), encoding="utf-8")


def render(folder: str, source: str, target: str, fmt: str) -> None:
    """Render one Quarto artifact when explicitly requested."""
    location = ROOT / folder
    quarto = shutil.which("quarto")
    if not quarto and os.name == "nt":
        candidate = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/Quarto/bin/quarto.exe"
        if candidate.is_file():
            quarto = str(candidate)
    if not quarto:
        raise FileNotFoundError("Quarto CLI was not found; install it or add it to PATH")
    print(f"Rendering {folder}/{source}", flush=True)
    environment = os.environ.copy()
    environment["QUARTO_PYTHON"] = sys.executable
    subprocess.run([quarto, "render", source, "--to", fmt, "--output", target],
                   cwd=location, env=environment, check=True)


def main() -> None:
    """Run the complete local replication with optional Quarto renders."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", action="store_true", help="Render the manuscript PDF")
    parser.add_argument("--dashboard", action="store_true", help="Render the interactive dashboard")
    args = parser.parse_args()
    if ROOT.name != "econ5371-football-forecast":
        raise RuntimeError("Run the copied code/reproduce.py from the project repository")
    sync_raw()
    sync_metadata()
    sync_code()
    run_stages()
    copy_outputs()
    write_receipt()
    if args.paper:
        render("paper", "paper.qmd", "Richards_Football_Forecast.pdf", "typst")
    if args.dashboard:
        render("dashboard", "forecast_dashboard.qmd", "forecast_dashboard.html", "dashboard")
    print("Replication complete. Review data/clean, output/, paper/, and dashboard/.")


if __name__ == "__main__":
    main()
