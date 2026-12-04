"""Audit FY2025 athletics-wide spending categories for the screenshot and 52 schools.

These categories are *not* the football-specific composition of the model input.
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "analysis_2026-11-20"
SOURCE = ROOT / "raw" / "Knight_Custom_Reporting_Athletics_Expenses_2005_2025.xlsx"
CATEGORIES = [
    "Excess Transfers Back", "Total Coaching Severance", "Other Expenses",
    "Medical", "Competition Guarantees - Expenses", "Recruiting",
    "Game Expenses and Travel", "Facilities, Debt Service, and Equipment",
    "Coaches Compensation", "Non-Coaching Athletics Staff Compensation",
    "Athlete Scholarships and Related Support", "Institutional NIL Revenue Share",
]

data = pd.read_excel(SOURCE, sheet_name="Data")
fy25 = data[data.Year.eq(2025)].copy()
if len(fy25) != 115 or fy25["IPEDS ID"].duplicated().any():
    raise ValueError("The original 115-institution FY2025 custom export changed")
missing_all = fy25[CATEGORIES].isna().all(axis=1)
if set(fy25.loc[missing_all, "Data"]) != {"University of Pittsburgh", "Temple University"}:
    raise ValueError("Unexpected schools with blank FY2025 athletics-wide categories")
reported = fy25[~missing_all].copy()
if len(reported) != 113 or reported[CATEGORIES].isna().any().any():
    raise ValueError("Unexpected partial/missing FY2025 expense categories")

cross = json.loads((OLD / "crosswalk_results.json").read_text())["finance_crosswalk"]
historical = pd.read_csv(OLD / "raw" / "finance_compiled.csv")
key = historical[historical.Data.isin(cross.values())][["Data", "IPEDS_ID"]].drop_duplicates()
ids = {int(row.IPEDS_ID): school for school, name in cross.items()
       for row in key[key.Data.eq(name)].itertuples()}
ids[214777] = "Penn State"
fy25["selected_school"] = fy25["IPEDS ID"].map(ids)
reported["selected_school"] = reported["IPEDS ID"].map(ids)
selected = reported[reported.selected_school.isin(cross)].copy()
if len(selected) != 52 or selected.selected_school.nunique() != 52:
    raise ValueError("Expected all 52 selected schools with reported FY2025 athletics-wide categories")

rows = []
for scope, subset in [("reported_113_in_115_row_export", reported), ("selected_52", selected)]:
    total = float(subset[CATEGORIES].sum().sum())
    for category in CATEGORIES:
        amount = float(subset[category].sum())
        rows.append({"scope": scope, "year": 2025, "schools": len(subset),
                     "category": category, "amount_usd": amount,
                     "share_of_displayed_total_percent": 100 * amount / total,
                     "displayed_total_usd": total,
                     "measure_scope": "athletics-wide, not football-specific"})
    print(scope, "schools", len(subset), "total", total,
          "positive institutional NIL rows", int(subset["Institutional NIL Revenue Share"].gt(0).sum()))
pd.DataFrame(rows).to_csv(ROOT / "athletics_expense_breakdown_FY2025.csv", index=False)
