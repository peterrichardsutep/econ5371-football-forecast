"""Normalize a Knight–Newhouse export with *Total Football Spending*.

Usage: python normalize_knight_finance.py path/to/official_export.csv
       python normalize_knight_finance.py path/to/custom_report.xlsx

The source is read only. Output is finance_normalized.csv plus reconciliation
and source_audit.json in this script's directory. All fiscal years 2014–2025
come from the official export. The frozen prior compilation is used only to
audit overlapping values; its different dollar convention is not mixed into
the updated model. The source's required credit is recorded in the audit.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "analysis_2026-11-20"


def read_source(path):
    """Load the supplied Knight–Newhouse workbook or CSV export."""
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path, sheet_name="Data")
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, low_memory=False)
    raise ValueError("Expected CSV or XLSX Knight export")


def choose(columns, candidates, label):
    """Find the first matching source column or fail with a clear error."""
    normalized = {str(c).lower().replace("_", " ").replace("-", " ").strip(): c for c in columns}
    for candidate in candidates:
        key = candidate.lower().replace("_", " ").replace("-", " ").strip()
        if key in normalized:
            return normalized[key]
    raise ValueError(f"The export lacks {label}. Columns: {list(columns)}")


def numeric(series):
    """Convert source amount cells to numeric values."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    return pd.to_numeric(series.astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce")


def main(source_path):
    """Normalize and validate the football spending source table."""
    path = Path(source_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    raw = read_source(path)
    year_col = choose(raw.columns, ["Year", "Fiscal Year", "FY", "fiscal_year"], "fiscal year")
    spend_col = choose(raw.columns, ["Total Football Spending", "Total_Football_Spending"],
                       "Total Football Spending; the athletics-wide categories are not equivalent")
    id_col = choose(raw.columns, ["IPEDS ID", "IPEDS_ID", "IPEDSID"], "IPEDS ID")
    name_col = choose(raw.columns, ["Data", "Institution", "School", "Institution Name"], "school name")

    cross = json.loads((OLD / "crosswalk_results.json").read_text())["finance_crosswalk"]
    historical = pd.read_csv(OLD / "raw" / "finance_compiled.csv")
    historical = historical[historical.Data.isin(cross.values())].copy()
    key = historical[["Data", "IPEDS_ID"]].drop_duplicates()
    if key.Data.duplicated().any():
        raise ValueError("Historical school-to-IPEDS mapping is not unique")
    id_to_school = {int(row.IPEDS_ID): school for school, old_name in cross.items()
                    for row in key[key.Data.eq(old_name)].itertuples()}
    # Verified in the student's FY2005–25 Knight custom-report workbook:
    # Penn State is 214777 there; the frozen compilation used 495767.
    id_to_school[214777] = "Penn State"
    name_to_school = {name: school for school, name in cross.items()}

    data = raw[[name_col, id_col, year_col, spend_col]].copy()
    data.columns = ["reported_name", "reported_ipeds", "fiscal_year", "football_spending"]
    data["reported_ipeds"] = numeric(data.reported_ipeds).astype("Int64")
    data["fiscal_year"] = numeric(data.fiscal_year).astype("Int64")
    data["football_spending"] = numeric(data.football_spending)
    data["school"] = data.reported_ipeds.map(id_to_school)
    missing_id = data.school.isna()
    data.loc[missing_id, "school"] = data.loc[missing_id, "reported_name"].map(name_to_school)
    data = data[data.school.isin(cross)].copy()
    data = data[data.fiscal_year.between(2014, 2025)].copy()
    if data.duplicated(["school", "fiscal_year"]).any():
        duplicates = data[data.duplicated(["school", "fiscal_year"], keep=False)]
        raise ValueError(f"Duplicate selected school-FY rows: {duplicates.head().to_dict('records')}")

    new = data[data.fiscal_year.between(2023, 2025)].copy()
    expected = pd.MultiIndex.from_product([sorted(cross), range(2023, 2026)], names=["school", "fiscal_year"])
    observed = pd.MultiIndex.from_frame(new[["school", "fiscal_year"]])
    missing = expected.difference(observed)
    if len(missing):
        raise ValueError(f"Missing {len(missing)} selected FY2023–25 rows: {list(missing[:15])}")
    if new.football_spending.isna().any() or (new.football_spending <= 0).any():
        bad = new[new.football_spending.isna() | new.football_spending.le(0)]
        raise ValueError(f"Missing/nonpositive football spending: {bad[['school','fiscal_year']].to_dict('records')}")

    old = historical[historical.year.between(2014, 2022)].copy()
    inverse = {v: k for k, v in cross.items()}
    old["school"] = old.Data.map(inverse)
    old = old[["school", "year", "Total_Football_Spending"]]
    old.columns = ["school", "fiscal_year", "football_spending"]
    if old.duplicated(["school", "fiscal_year"]).any() or old.football_spending.isna().any():
        raise ValueError("Historical FY2014–22 finance values are incomplete or duplicated")
    if len(old) != 52 * 9:
        raise ValueError(f"Historical panel size is {len(old)}, expected 468")

    overlap = data[data.fiscal_year.between(2014, 2022)].merge(
        old, on=["school", "fiscal_year"], how="inner", suffixes=("_official", "_old"))
    if not overlap.empty:
        overlap["absolute_difference"] = overlap.football_spending_official - overlap.football_spending_old
        overlap["relative_difference_percent"] = 100 * overlap.absolute_difference / overlap.football_spending_old
        overlap.sort_values(["school", "fiscal_year"]).to_csv(ROOT / "finance_overlap_reconciliation.csv", index=False)
    # The old compilation differs by a nearly uniform year-specific factor in
    # FY2014–20, while FY2021–22 match exactly. Mixing its adjusted historical
    # amounts with current-dollar new records would create an artificial trend.
    combined = data[["school", "fiscal_year", "football_spending"]].copy()
    combined["source_provenance"] = "official Knight-Newhouse export supplied by student"
    combined = combined.sort_values(["school", "fiscal_year"])
    if len(combined) != 52 * 12:
        raise ValueError(f"Combined panel size is {len(combined)}, expected 624")
    combined.to_csv(ROOT / "finance_normalized.csv", index=False)

    hash_value = hashlib.sha256(path.read_bytes()).hexdigest()
    try:
        source_label = path.relative_to(ROOT).as_posix()
    except ValueError:
        source_label = path.name
    audit = {"source_file": source_label, "source_sha256": hash_value,
             "required_credit": "KNIGHT-NEWHOUSE COLLEGE ATHLETICS DATABASE",
             "measure": "Total Football Spending: total football operating expenses, NCAA MFRS Line 45 by sport",
             "source_columns": {"year": str(year_col), "spending": str(spend_col),
                                "id": str(id_col), "name": str(name_col)},
             "official_selected_rows_by_year": {str(y): int(n) for y, n in data.groupby("fiscal_year").size().items()},
             "new_selected_rows": len(new), "overlap_rows": len(overlap),
             "overlap_largest_absolute_relative_difference_percent": float(overlap.relative_difference_percent.abs().max()) if len(overlap) else None,
             "note": "Official source used for all FY2014–25 records; old compilation compared separately and has uniform year-level differences in FY2014–20."
             }
    (ROOT / "source_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python normalize_knight_finance.py <official CSV or XLSX>")
    main(sys.argv[1])
