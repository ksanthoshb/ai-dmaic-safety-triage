# Rule: Data Hygiene (mirrors CLAUDE.md)

## Official sources only
- Complaints ZIP: https://static.nhtsa.gov/odi/ffdd/cmpl/FLAT_CMPL.zip
- Complaints Dict: https://static.nhtsa.gov/odi/ffdd/cmpl/CMPL.txt
- Recalls ZIP (post-2010): https://static.nhtsa.gov/odi/ffdd/rcl/FLAT_RCL_POST_2010.zip
- Recalls Dict: https://static.nhtsa.gov/odi/ffdd/rcl/RCL.txt

## Schema handling
- NEVER hardcode column indices for FLAT_CMPL or FLAT_RCL_POST_2010.
- Always parse column names and the column count dynamically from `CMPL.txt` and
  `RCL.txt`, and assert that every TSV row has exactly that many fields.
- NHTSA adds fields from time to time (May 2025: `DO_NOT_DRIVE` and `PARK_OUTSIDE` in
  recalls; April 30, 2026: Fields 50-51 in complaints). A schema mismatch must fail
  loudly. Never pad or truncate rows silently.

## Cleaning
- Always deduplicate complaints on `ODINO`. Aggregate multi-component rows cleanly
  and keep the combined `COMPDESC` list.
- Keep the raw, pre-dedup parse as well, for audit.
- Always flag placeholder `YEARTXT == "9999"` and invalid dates in data audit reports.

## Storage & secrets
- NEVER commit anything in `data/`, `.tmp/`, or `.env`. These must stay in `.gitignore`.
- Temporary and cache files go in `.tmp/` in the repo root on D:\ (never C:\).
- `.env.example` holds placeholders only. Never put real keys in it.

## Provenance
- NEVER fabricate metrics, sample labels, recall dates, or ROI numbers.
- Every number cited in Markdown docs must come from a script output saved to
  `data/processed/` or `evals/`.
