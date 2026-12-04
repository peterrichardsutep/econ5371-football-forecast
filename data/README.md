# Data locations

- `raw/legacy_compiled/`: archived historical finance and standings CSV source snapshots.
- `raw/knight_espn_cpi/`: original Knight–Newhouse custom-report workbooks, ESPN JSON standings responses, and CPI CSV.
- `raw/football_features/`: archived College Football Data API JSON and SportsDataverse Parquet files.
- `clean/`: selected regenerated analysis tables, including the 52-school panel and richer feature panels.

The same raw bytes are staged in `research/*/raw/` because the saved scripts use those relative locations. `code/reproduce.py` checks their hashes against `data/raw/` before running. The original source files are copied without editing; processed data are separately labeled clean. Source URLs, retrieval details, coverage, and file hashes are documented in `research/rich_panel_2026-12-02/SOURCE_AUDIT.md` and the source ledgers beside it.

Knight–Newhouse must be credited for noncommercial use; its [terms](https://www.knightnewhousedata.org/privacy-policy-and-terms-of-use) describe the downloaded data as copyright protected. Review redistribution before committing the raw workbook to the public repository.
