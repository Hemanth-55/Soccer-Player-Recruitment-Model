# Soccer Player Recruitment — ISOM 835 final project

**Hemanth Kumar Gopi | Solo project**

## Summary and objective
Predict next-season total league goals + assists (G+A) for outfield players from Europe's five biggest leagues, then prioritize a scouting shortlist. This course project is separate from the repository's existing per-90 forecasting project. It does not estimate salary or transfer value.

## Data and method
- Kaggle/FBref [2024–25 v43](https://www.kaggle.com/datasets/hubertsidorowicz/football-players-stats-2024-2025) and [2025–26 v36](https://www.kaggle.com/datasets/hubertsidorowicz/football-players-stats-2025-2026). 1,638 matched outfield players; prior-season features only, next-season G+A as target.
- 1,048 fitting, 262 calibration, 328 held-out test players; same season-pair and reused test split, not a true future-season evaluation.
- Python, pandas, scikit-learn, RandomizedSearchCV, MAPIE, SHAP, matplotlib. Ten hyperparameter settings in five-fold CV. Pipeline fits preprocessing inside folds.

## Submitted reference results
| Model | MAE (G+A) |
|---|---:|
| Training average | 3.342 |
| Repeat last season | 3.037 |
| Linear regression (1,310 fit) | 2.416 |
| Linear regression (1,048 fit) | 2.454 |
| Tuned gradient boosting (1,048 fit) | 2.434 |

90.2% interval coverage (296/328); forwards MAE 3.52 and coverage 78.4%. Top-20 model shortlist: 12/20 actual 10+ G+A; previous-season top 20: 11/20. Compared with the wider 40-player list, 20 reviews cost $5,000 less at an assumed $250 per review, but find eight fewer hits. No actual savings are demonstrated.

![Model comparison](visualizations/model_comparison.svg)
![Position errors](visualizations/position_errors.svg)
![Prediction intervals](visualizations/player_intervals.svg)

## Files
- [Notebook](HemanthKumarGopi_notebook.ipynb) · [Open in Colab](https://colab.research.google.com/github/Hemanth-55/Soccer-Player-Recruitment-Model/blob/main/course-project/HemanthKumarGopi_notebook.ipynb)
- [Two-page executive memo](HemanthKumarGopi_memo.pdf)
- [Visualizations](visualizations/)

## How to run
1. Open the notebook in Google Colab.
2. Select Runtime → Run all. The first cell installs KaggleHub, MAPIE and SHAP; the data cell downloads the original pinned versions.
3. Check the computed scores, waterfall plots, shortlist, sliced errors and final model card. Save the notebook with visible outputs and download it for Canvas.

**Reproducibility note:** the supplied Milestone 3 notebook had no stored outputs. This notebook preserves its modeling code and the reported results from the submitted Milestone 4 PDF as a clearly labeled reference; the full run is not independently verified here. No fabricated execution results. The `visualizations` charts are reconstructed from the submitted PDF, plus the original Milestone 2 charts where labeled. Players who leave the Big-5 are excluded; future playing time, injuries and costs are unknown. Use human scouting and validate on a later season before use.