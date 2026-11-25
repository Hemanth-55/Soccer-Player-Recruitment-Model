# Soccer Player Recruitment Model: session context

Forecasts next-season goals + assists per 90 for 941 Big-5 league players (FBref data via Kaggle). Started as the ISOM 835 ML project.
Claude: read this file, then `notes/`, at the start of every session.

## The project
- Run: `pip install -r requirements.txt`, add the two CSVs to `data/` (see `data/README.md`), then `python src/pipeline.py` (train, evaluate, write `outputs/`) and `python src/charts.py` (`figures/` + `outputs/site.json`).
- Headline (held-out test, 189 players): R² 0.68, Spearman 0.82, MAE 0.098. Ridge + random forest blend beats last-season rate and the xG+xAG baseline.
- Key files: `src/pipeline.py`, `src/charts.py`, `outputs/metrics.json`, `outputs/forecast_2026_27.csv`.
- Downstream: `outputs/site.json` feeds the soccer scout on the portfolio, and the profile repo (Hemanth-55) uses `scripts/data/soccer-test.json`. If the numbers change, update both and the README.
- Test set is used once. Never tune on it.

## Rules
- **North star:** Hemi is becoming a consultant / advisor to the sports industry. Frame every output (README, demo, deck, résumé line) as decision → data → logic → recommendation → impact. See https://github.com/Hemanth-55/Tamil-/blob/main/notes/north-star.md
- Apple-level quality: minimal, professional, clear to a layman at a glance. Speak to tech people, no gimmicks.
- Never describe projects as done at BU.
- Never commit secrets, raw licensed data or large media.

## Session routine
- Start: `/session-start` · End: `/session-end` (log, commit, `git pull --rebase`, push)
- Several sessions can share this repo; the notes are the shared memory. Facts come only from the repo, the notes and Hemi. Ask, don't guess.

## Related
- Hub: https://github.com/Hemanth-55/Tamil- (index of all repos in `notes/repos.md`)
- Portfolio: https://github.com/Hemanth-55/Portfolio-Website (live: hemanthkumargopi.vercel.app)
