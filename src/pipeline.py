"""
Soccer Player Recruitment Model
--------------------------------
Forecast a player's next-season goal contributions (goals + assists per 90 minutes)
from this season's statistics, for Big-5 European league outfield players.

Two models:
  * rich      — uses every 2024-25 stat (incl. xG, xAG, passing, chance creation) to predict 2025-26.
  * portable  — uses only stats published in both seasons, so it can be re-applied to 2025-26
                data to forecast 2026-27 (the season clubs are recruiting for now).

Run:  python src/pipeline.py
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "outputs"
SEED = 42
MIN_MINUTES = 900          # ~10 full matches: below this, per-90 rates are too noisy

# columns summed when a player appears for two clubs in one season (January transfers)
COUNT_COLS = ["MP", "Starts", "Min", "Gls", "Ast", "G+A", "G-PK", "PK", "PKatt", "CrdY", "CrdR",
              "xG", "npxG", "xAG", "PrgC", "PrgP", "PrgR", "Sh", "SoT", "KP", "PPA", "CrsPA", "xA",
              "SCA", "GCA", "Touches", "Att Pen", "Att 3rd_stats_possession", "Succ", "Carries", "CPA",
              "Subs", "Fls", "Fld", "Off", "Crs", "Int", "TklW", "Tkl+Int", "Recov", "onG", "onGA"]
PER90 = ["Gls", "Ast", "G+A", "G-PK", "xG", "npxG", "xAG", "PrgC", "PrgP", "PrgR", "Sh", "SoT", "KP",
         "PPA", "CrsPA", "xA", "SCA", "GCA", "Touches", "Att Pen", "Att 3rd_stats_possession", "Succ",
         "Carries", "CPA", "Fls", "Fld", "Off", "Crs", "Int", "TklW", "Tkl+Int", "Recov", "onG", "onGA"]


def primary_pos(p: str) -> str:
    p = str(p).split(",")[0]
    return {"FW": "FW", "MF": "MF", "DF": "DF", "GK": "GK"}.get(p, "MF")


def season_table(path: Path) -> pd.DataFrame:
    """One row per player-season: sums counting stats across clubs, keeps the club with most minutes."""
    d = pd.read_csv(path)
    d["Born"] = d["Born"].fillna(0).astype(int)
    d["key"] = d["Player"].astype(str).str.strip() + "|" + d["Born"].astype(str)
    cols = [c for c in COUNT_COLS if c in d.columns]
    for c in cols:
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0)
    main = d.sort_values("Min", ascending=False).drop_duplicates("key")[["key", "Player", "Born", "Age", "Pos", "Squad", "Comp", "Nation"]]
    agg = d.groupby("key")[cols].sum().reset_index()
    t = main.merge(agg, on="key")
    t["pos"] = t["Pos"].map(primary_pos)
    t["league"] = t["Comp"].str.split(" ", n=1).str[1]
    t["nineties"] = t["Min"] / 90
    for c in PER90:
        if c in t.columns:
            t[c + "_p90"] = t[c] / t["nineties"].clip(lower=1e-9)
    if {"Gls", "xG"} <= set(t.columns):
        t["finishing_p90"] = (t["Gls"] - t["xG"]) / t["nineties"]       # over/under-performance vs xG
    if {"SoT", "Sh"} <= set(t.columns):
        t["sot_rate"] = np.where(t["Sh"] > 0, t["SoT"] / t["Sh"].replace(0, np.nan), 0)
    t["start_share"] = t["Starts"] / t["MP"].clip(lower=1)
    t["mins_share"] = t["Min"] / (38 * 90)
    return t


def build_pairs(prev: pd.DataFrame, nxt: pd.DataFrame) -> pd.DataFrame:
    a = prev[(prev["Min"] >= MIN_MINUTES) & (prev["pos"] != "GK")]
    b = nxt[(nxt["Min"] >= MIN_MINUTES)][["key", "G+A_p90", "G+A", "Min", "Squad", "league"]].rename(
        columns={"G+A_p90": "target", "G+A": "next_GA", "Min": "next_Min", "Squad": "next_Squad", "league": "next_league"})
    return a.merge(b, on="key", how="inner")


def feature_sets(prev: pd.DataFrame, nxt_cols: set[str]):
    num_rich = [c for c in prev.columns if c.endswith("_p90")] + ["finishing_p90", "sot_rate", "start_share", "mins_share", "Age"]
    num_rich = list(dict.fromkeys(c for c in num_rich if c in prev.columns))
    portable = [c for c in num_rich if c in nxt_cols]
    return num_rich, portable


def make_models(num: list[str]):
    cat = ["pos", "league"]
    pre_lin = ColumnTransformer([("n", StandardScaler(), num), ("c", OneHotEncoder(handle_unknown="ignore"), cat)])
    pre_tree = ColumnTransformer([("n", "passthrough", num), ("c", OneHotEncoder(handle_unknown="ignore"), cat)])
    return {
        "Ridge regression": Pipeline([("p", pre_lin), ("m", RidgeCV(alphas=np.logspace(-2, 3, 30)))]),
        "Random forest": Pipeline([("p", pre_tree), ("m", RandomForestRegressor(n_estimators=500, min_samples_leaf=5, max_features=0.4, random_state=SEED, n_jobs=-1))]),
        "Gradient boosting": Pipeline([("p", pre_tree), ("m", HistGradientBoostingRegressor(learning_rate=0.04, max_iter=400, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, random_state=SEED))]),
        "Ridge + forest blend": VotingRegressor([
            ("ridge", Pipeline([("p", pre_lin), ("m", RidgeCV(alphas=np.logspace(-2, 3, 30)))])),
            ("forest", Pipeline([("p", pre_tree), ("m", RandomForestRegressor(n_estimators=500, min_samples_leaf=5, max_features=0.4, random_state=SEED, n_jobs=-1))]))]),
    }


def scores(y, p) -> dict:
    k = max(10, int(len(y) * 0.1))
    top_true, top_pred = set(np.argsort(-y)[:k]), set(np.argsort(-p)[:k])
    return {"MAE": float(mean_absolute_error(y, p)), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": float(r2_score(y, p)), "Spearman": float(spearmanr(y, p).statistic),
            "Top10pct_hit_rate": len(top_true & top_pred) / k}


def run():
    OUT.mkdir(exist_ok=True)
    s24 = season_table(DATA / "players_2024_2025.csv")
    s25 = season_table(DATA / "players_2025_2026.csv")
    pairs = build_pairs(s24, s25)
    rich, portable = feature_sets(s24, set(s25.columns))
    y = pairs["target"].to_numpy()
    idx_tr, idx_te = train_test_split(np.arange(len(pairs)), test_size=0.2, random_state=SEED)
    report = {"n_players": int(len(pairs)), "n_train": int(len(idx_tr)), "n_test": int(len(idx_te)),
              "min_minutes": MIN_MINUTES, "target": "goals + assists per 90, next season",
              "features": {"rich": len(rich), "portable": len(portable)}, "models": {}}

    # baselines analysts actually use
    base = {"Last season's G+A per 90": pairs["G+A_p90"].to_numpy()}
    if "xG_p90" in pairs and "xAG_p90" in pairs:
        base["Last season's xG + xAG per 90"] = (pairs["xG_p90"] + pairs["xAG_p90"]).to_numpy()
    for n, p in base.items():
        report["models"][n] = {"kind": "baseline", "test": scores(y[idx_te], p[idx_te])}

    best = {}
    for tag, feats in (("rich", rich), ("portable", portable)):
        X = pairs[feats + ["pos", "league"]]
        cv = KFold(5, shuffle=True, random_state=SEED)
        cands = {}
        for name, m in make_models(feats).items():
            oof = cross_val_predict(m, X.iloc[idx_tr], y[idx_tr], cv=cv)
            cands[name] = mean_absolute_error(y[idx_tr], oof)
            m.fit(X.iloc[idx_tr], y[idx_tr])
            report["models"][f"{name} ({tag})"] = {"kind": tag, "cv_MAE": float(cands[name]), "test": scores(y[idx_te], m.predict(X.iloc[idx_te]))}
        pick = min(cands, key=cands.get)                 # chosen on cross-validation, never on test
        model = make_models(feats)[pick].fit(X.iloc[idx_tr], y[idx_tr])
        best[tag] = (pick, model, feats)
        report[f"best_{tag}"] = pick

    # permutation importance of the rich winner on the test split
    pick, model, feats = best["rich"]
    Xte = pairs.iloc[idx_te][feats + ["pos", "league"]]
    pi = permutation_importance(model, Xte, y[idx_te], n_repeats=15, random_state=SEED, scoring="neg_mean_absolute_error")
    imp = sorted(zip(feats + ["pos", "league"], pi.importances_mean), key=lambda t: -t[1])[:10]
    report["importance_rich"] = [{"feature": f, "mae_increase": float(v)} for f, v in imp]

    # test-set predictions for charts / website
    test = pairs.iloc[idx_te][["Player", "Squad", "next_Squad", "league", "pos", "Age", "G+A_p90", "target", "next_GA", "next_Min"]].copy()
    test["pred"] = model.predict(Xte)
    test.round(3).to_csv(OUT / "test_predictions_2025_26.csv", index=False)

    # refit portable winner on all pairs, forecast 2026-27 from 2025-26 stats
    pick_p, model_p, feats_p = best["portable"]
    model_p = make_models(feats_p)[pick_p].fit(pairs[feats_p + ["pos", "league"]], y)
    cur = s25[(s25["Min"] >= MIN_MINUTES) & (s25["pos"] != "GK")].copy()
    cur["forecast_GA_p90_2026_27"] = model_p.predict(cur[feats_p + ["pos", "league"]])
    fc = cur[["Player", "Squad", "league", "pos", "Age", "Min", "G+A", "G+A_p90", "forecast_GA_p90_2026_27"]].sort_values("forecast_GA_p90_2026_27", ascending=False)
    fc.round(3).to_csv(OUT / "forecast_2026_27.csv", index=False)
    report["forecast_rows"] = int(len(fc))

    json.dump(report, open(OUT / "metrics.json", "w"), indent=2)
    return report, test, fc


if __name__ == "__main__":
    r, _, _ = run()
    print(json.dumps({k: v for k, v in r.items() if k != "models"}, indent=2))
    for name, m in r["models"].items():
        t = m["test"]
        print(f"{name:42s} MAE {t['MAE']:.3f}  R2 {t['R2']:.3f}  rho {t['Spearman']:.3f}  top10% hit {t['Top10pct_hit_rate']:.2f}" + (f"  cvMAE {m['cv_MAE']:.3f}" if 'cv_MAE' in m else ""))
