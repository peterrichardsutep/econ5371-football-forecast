# Can Spending Predict Wins—and Can Wins Predict Spending?

Peter Richards · ECON 5371 · December 2026

This repository contains the final paper, the archived data used for its retrospective forecast tests, the Python replication pipeline, calculated tables and figures, and an interactive Quarto dashboard.

**Research question.** Does reported football spending improve a 52-school panel forecast of next-season win percentage beyond a program's own record, and does winning improve a forecast of subsequent reported spending? The paper evaluates 416 held-out win forecasts for 2018–2025. Its conclusions concern predictive information, not causal returns or comprehensive third-party NIL payments.

## Read the work

1. [Final paper PDF](paper/Richards_Football_Forecast.pdf) (17 pages).
2. [Paper Quarto source](paper/paper.qmd).
3. [Live interactive dashboard](https://peterrichardsutep.github.io/econ5371-football-forecast/dashboard/forecast_dashboard.html), [archived dashboard HTML](dashboard/forecast_dashboard.html), and [dashboard Quarto source](dashboard/forecast_dashboard.qmd).
4. [Calculated result tables](output/tables/) and [figures](output/figures/).

## Replicate from a fresh clone

Python 3.13.5 and Quarto 1.10.18 were used for the saved outputs. Install Python 3.13 and Quarto before starting; the Python libraries are pinned in `requirements.txt`. No API key is needed because the dated source snapshots are included. The commands below use PowerShell from the repository root; on macOS or Linux, activate the equivalent virtual environment and use `python3` where appropriate.

```powershell
git clone https://github.com/peterrichardsutep/econ5371-football-forecast.git
cd econ5371-football-forecast
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe code/reproduce.py --paper --dashboard
```

If the Windows `py` launcher is unavailable, use `python -m venv .venv` for the environment creation step after confirming `python --version` reports Python 3.13. In Positron, selecting an installed Python 3.13 interpreter and creating `.venv` from it is equivalent.

The final command rebuilds the matched panel and forecasts in stage order, checks hashes for 139 archived feature files, verifies headline results, refreshes `data/clean/` and `output/`, and renders both Quarto artifacts. It writes an untracked local receipt to `docs/LOCAL_REPLICATION_RECEIPT.json`. For a faster analysis-only rerun, omit `--paper --dashboard`. To render only the paper later, enter `paper/` and run `quarto render paper.qmd --to typst --output Richards_Football_Forecast.pdf`. Quarto must be installed and on `PATH` for the two render flags.

The pipeline creates `research/` as a local working directory from `data/raw/` and `code/`. The repository intentionally does not include this duplicated working tree. The paper's displayed numbers are fixed in the manuscript; the verifier checks its result rows against calculated output. If the archived inputs or code are changed, rerun the pipeline and reconcile the paper before treating the PDF as updated.

## Repository map

| Path | Purpose |
| --- | --- |
| `data/raw/` | Original downloaded Knight–Newhouse, ESPN, College Football Data, SportsDataverse, and CPI snapshots, plus archived crosswalk and source hash ledgers. |
| `data/clean/` | Generated matched school-year and enriched feature panels. |
| `code/reproduce.py` | One ordered entry point; stage scripts are under `code/<stage>/`. |
| `output/tables/`, `output/figures/` | Generated evidence behind the reported comparisons. |
| `paper/` | Final PDF, Quarto source, and the figures used in it. |
| `dashboard/` | Interactive HTML, Quarto source, CSS, and required HTML assets. |

## Sources and measurement

Reported football expenditure comes from the [Knight–Newhouse College Athletics Database](https://www.knightnewhousedata.org/about-the-data), custom **Total Football Spending** report for FY2014–FY2025. Football results and features come from archived [College Football Data](https://collegefootballdata.com/), [SportsDataverse](https://github.com/sportsdataverse/cfbfastR-cfb-data), and ESPN snapshots. The inflation sensitivity uses [FRED CPIAUCSL](https://fred.stlouisfed.org/series/CPIAUCSL). The source-specific methods, limitations, and full references are in the paper. The financial series records institutional spending; it is not a complete measure of third-party NIL compensation. The additional football features support retrospective comparisons because their historical release vintages have not all been established.

Downloaded sources are included for noncommercial academic replication with attribution to their publishers. See the [Knight–Newhouse terms](https://www.knightnewhousedata.org/privacy-policy-and-terms-of-use) and each source's terms before redistributing them elsewhere. No API credential or course-only Blackboard file is in the submission tree.

## Research integrity

The paper includes an AI disclosure before its references, describing OpenAI assistance with source discovery, drafting, code, and reproducibility work. Results were calculated from the archived source files; no synthetic observations are used.
