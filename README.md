# RECF Achieve scouting data

Team ratings, events, matches, and solo scores for RECF Achieve (not VEX V5). Used by https://scout.cozmotic.com.

## Use it
Anyone may use this for anything. No permission or credit is needed.

Raw files are at `https://raw.githubusercontent.com/HHRobotic/recf-scout-data/main/out/v1/teams.json`. Swap the file name for any file below. `files.json` lists them in a machine-readable form.

| File in `out/v1/` | Contents |
|---|---|
| `meta.json` | Update time, method version, counts |
| `teams.json`, `teams/<team>.json` | Ratings and records; one team's events and matches |
| `events.json`, `events/<id>.json` | Event list; one event's matches, rankings, and solo scores |
| `regions.json` | Regional summaries |
| `solo.json` | Solo score rankings |
| `accuracy.json` | Prediction accuracy, overall and by region |

`out/ratings.csv` and `out/solo_scores.csv` hold the ratings and solo tables as spreadsheets.

## Things to know
- This is an independent project. It is not run or endorsed by RECF.
- The source is the public RECF Events API. No clear terms for reuse were found, so the licenses here only cover this project's own code and calculated values.
- Ratings and predictions are estimates. Comparisons between teams that are not connected through shared matches are less certain.
- Please read the files from here instead of calling the RECF API again.

## Licenses
Code: MIT No Attribution (`LICENSE`). Data: CC0 1.0 (`LICENSE-DATA`).
