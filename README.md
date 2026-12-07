# Soccer Player Recruitment Model

**Forecasting next-season goal contributions for 941 Big-5 league players.**
A recruitment tool that estimates how many goals and assists per 90 minutes a player will produce next season, from this season's data.

| R² | Error vs last season's rate | Ranking accuracy (Spearman) | Players forecast for 2026–27 |
|:-:|:-:|:-:|:-:|
| **0.68** | **−19%** | **0.82** | **1,484** |

<sub>Held-out test set of 189 players the model never saw during training or model selection.</sub>

<img src="figures/predicted_vs_actual.png" alt="Predicted versus actual goals plus assists per 90 for 189 held-out players. R squared 0.68." width="100%">

## Why

Scouting departments can't watch every player in five leagues. The usual shortcut, "he scored a lot last season", is noisy: a hot finishing streak rarely repeats. This model separates repeatable signal (shot volume, box presence, chance quality) from luck, so a recruitment team can rank targets for the season they're actually signing for.

## Approach

| | |
|---|---|
| **Data** | FBref statistics for every Big-5 player, 2024–25 and 2025–26 (Kaggle). Mid-season transfers are merged into one player-season. |
| **Sample** | Outfield players with at least 900 minutes in both seasons: 941 players. |
| **Target** | Goals + assists per 90 minutes in the following season. |
| **Features** | 39 signals from the previous season, all per 90: shots, shots on target, xG, npxG, xA, touches in the box, progressive actions, shot- and goal-creating actions, plus finishing over/under xG, age, minutes share, position and league. |
| **Validation** | 80/20 train/test split. Models compared with 5-fold cross-validation on the training set only; the test set is used once, at the end. |
| **Models** | Ridge regression, random forest, gradient boosting, and a ridge + random forest blend (selected by cross-validation). |

## Results

<img src="figures/model_comparison.png" alt="Mean absolute error by model. The final blend has 19 percent less error than last season's rate." width="100%">

| Model (test set) | MAE | R² | Spearman |
|---|:-:|:-:|:-:|
| Last season's G+A per 90 | 0.121 | 0.48 | 0.73 |
| Last season's xG + xAG per 90 (analyst baseline) | 0.100 | 0.69 | 0.80 |
| **Ridge + forest blend** | **0.098** | **0.68** | **0.82** |
| Portable blend (no xG data) | 0.099 | 0.66 | 0.81 |

- **19% less error** than projecting last season's output forward.
- **Matches the xG + xAG baseline** analysts rely on, while **ranking players better**, which is what a shortlist needs.
- The **portable model** uses only stats published every season, with no xG, and still reaches R² 0.66. That's what makes the 2026–27 forecast possible.

<img src="figures/top_drivers.png" alt="Top drivers: shots per 90, shots on target per 90, expected goals per 90, touches in the box per 90." width="100%">

**What predicts future output:** shot volume, then shot quality and box presence. Last season's raw goal tally matters far less than it looks.

## 2026–27 forecast

The portable model, refit on all players and applied to 2025–26 data, forecasts every outfield player with 900+ minutes. Full list: [`outputs/forecast_2026_27.csv`](outputs/forecast_2026_27.csv).

<img src="figures/u24_watchlist.png" alt="Under-24 watchlist for 2026-27." width="100%">

Forecasts pull exceptional seasons toward the mean. That's intended: it's the model's way of saying a career-best year is unlikely to repeat in full.

## Limitations

- Two seasons give one season-to-season pair, so the model learns from a single transition.
- Minutes, injuries and role changes aren't forecast; the target is a rate, not a season total.
- Team context (a move to a stronger attack, a new manager) isn't modelled.
- FBref's 2025–26 export has fewer stat groups, which is why the forecast uses the portable model.

## Run it

```bash
pip install -r requirements.txt
# add the two CSVs to data/ (see data/README.md)
python src/pipeline.py   # trains, evaluates, writes outputs/
python src/charts.py     # writes figures/ and outputs/site.json
```

## Repository

```
src/pipeline.py      data prep, features, model selection, evaluation, forecast
src/charts.py        presentation charts and website data
outputs/             metrics.json · test predictions · 2026–27 forecast
figures/             charts used above
```

---

<sub>Hemanth Kumar Gopi · <a href="https://hemanthkumargopi.vercel.app">hemanthkumargopi.vercel.app</a> · Data: FBref via Kaggle</sub>


## ISOM 835 course submission

[Final course project: total next-season goals + assists](course-project/README.md). This is a separate retrospective experiment from the per-90 model above.
