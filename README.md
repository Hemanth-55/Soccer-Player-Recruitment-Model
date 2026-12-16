<img src="assets/hemi-header.svg" alt="Soccer Player Recruitment. Who should a club scout first? Next-season goals + assists, ranked. By Hemi, Hemanth Kumar Gopi." width="100%">

# Soccer Player Recruitment Model

**Who should a soccer club scout first?**  
Predict next-season total goals and assists, then turn the prediction into a practical recruitment shortlist.

Hemanth Kumar Gopi · ISOM 835 · Suffolk University · Solo project

[Open notebook in Colab](https://colab.research.google.com/github/Hemanth-55/Soccer-Player-Recruitment-Model/blob/main/course-project/HemanthKumarGopi_notebook.ipynb) | [Notebook](course-project/HemanthKumarGopi_notebook.ipynb) | [Executive memo (PDF)](course-project/HemanthKumarGopi_memo.pdf) | [Visualizations](course-project/visualizations/)

## Summary

| Study cohort | Test MAE | Error reduction vs last season | 90% interval coverage |
|---:|---:|---:|---:|
| 1,638 | 2.434 | 19.9% | 90.2% |

The model's top 20 identified 12 players with at least 10 goals and assists, compared with 11 using last-season ranking at the same budget. These figures are from the retrospective project evaluation.

## Objectives

- Predict one player's total league goals and assists one season ahead.
- Prioritize 20 players for scouting, rather than automatically recommend a signing.
- Show the uncertainty in each prediction and where the model is less reliable.

## Data

Two public Kaggle/FBref light CSV files: [2024–25](https://www.kaggle.com/datasets/hubertsidorowicz/football-players-stats-2024-2025) (version 43) and [2025–26](https://www.kaggle.com/datasets/hubertsidorowicz/football-players-stats-2025-2026) (version 36). The five leagues are the Premier League, La Liga, Bundesliga, Serie A and Ligue 1.

I combine multi-club records, match players by name and birth year, and exclude goalkeepers. The model uses age, position, league, minutes, starts, shots and other prior-season statistics including per-90 features. Only 2025–26 goals plus assists is used as the outcome.

## Model and evaluation

- 1,048 fitting and tuning players, 262 calibration players, and 328 held-out test players.
- Gradient boosting with three hyperparameters tuned inside five-fold cross-validation (10 combinations).
- Imputation and encoding are fitted in the pipeline. No next-season statistic enters the predictors.
- MAE measures the typical error in goals plus assists. The shortlist hit rate evaluates the business decision.

| Model | Test MAE (lower is better) |
|---|---:|
| Training average | 3.342 |
| Repeat last season | 3.037 |
| Linear regression (1,310 fit) | 2.416 |
| Linear regression (1,048 fit) | 2.454 |
| Tuned gradient boosting (1,048 fit) | 2.434 |

![Model comparison](course-project/visualizations/model_comparison.svg)

Boosting is slightly better than linear regression on equal fitting rows, but the original linear model with more training rows had a slightly lower error. This is a held-out-player evaluation within one season transition, not independent future-season validation. The earlier test split was reused.

## Decision and value

| Scouting list | Reviews | Actual 10+ G+A | Hit rate | Assumed cost |
|---|---:|---:|---:|---:|
| Model top 20 | 20 | 12 | 60% | $5,000 |
| Last-season top 20 | 20 | 11 | 55% | $5,000 |
| Last-season top 40 | 40 | 20 | 50% | $10,000 |

Assume $250 per detailed review. Starting with 20 reviews instead of 40 costs $5,000 less in this example, but identifies eight fewer high-output players. The wider list would cost $625 per additional hit. The club should decide whether those extra opportunities justify the cost. This is a planning assumption, not measured savings or a transfer valuation.

## Trust and limitations

MAPIE 90% intervals covered 296 of 328 test outcomes (90.2%). SHAP explains three individual players. Forwards were the hardest group: MAE 3.52 and coverage 78.4%, compared with midfielders 2.48 and defenders 1.61 MAE.

![Prediction intervals](course-project/visualizations/player_intervals.svg)

![Position errors](course-project/visualizations/position_errors.svg)

Players who leave the top five leagues are excluded. The model does not predict future injuries, minutes, role changes, defensive contribution or actual salaries and transfer fees. Future-season validation is needed before club use.

## Tools and how to run

Python · pandas · scikit-learn · RandomizedSearchCV · MAPIE · SHAP · matplotlib

1. Open the [Colab notebook](https://colab.research.google.com/github/Hemanth-55/Soccer-Player-Recruitment-Model/blob/main/course-project/HemanthKumarGopi_notebook.ipynb).
2. Choose **Runtime → Run all**. It downloads the pinned Kaggle datasets and generates the model comparison, intervals, SHAP waterfalls, slice errors, shortlist and model card.
3. Save the executed notebook with outputs visible.

The current notebook includes the reported historical results; the full pipeline needs to be rerun with the original data to confirm them. The visualizations are based on the submitted evaluation. The notebook ends with the model card.

## Project files

```
course-project/
  HemanthKumarGopi_notebook.ipynb
  HemanthKumarGopi_memo.pdf
  visualizations/
```

The existing [per-90 forecasting experiment](PER90_EXPERIMENT.md) is a separate exploratory project. Its target, cohort and results are different from this course submission.
