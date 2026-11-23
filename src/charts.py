"""Presentation charts + website data. Run after pipeline.py:  python src/charts.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT, FIG = ROOT / "outputs", ROOT / "figures"
FIG.mkdir(exist_ok=True)
for f in (ROOT / "assets" / "fonts").glob("*.ttf"):
    font_manager.fontManager.addfont(str(f))

INK, SUB, GRID, BG, ACC, MUTED = "#1D1D1F", "#6E6E73", "#E8E8ED", "#FFFFFF", "#0071E3", "#C7C7CC"
plt.rcParams.update({
    "font.family": "Inter", "font.size": 12, "text.color": INK, "axes.labelcolor": SUB,
    "axes.edgecolor": GRID, "xtick.color": SUB, "ytick.color": SUB, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "figure.facecolor": BG, "axes.facecolor": BG,
    "savefig.facecolor": BG, "savefig.dpi": 200,
})

NAMES = {"Sh_p90": "Shots per 90", "SoT_p90": "Shots on target per 90", "xG_p90": "Expected goals (xG) per 90",
         "Att Pen_p90": "Touches in the box per 90", "npxG_p90": "Non-penalty xG per 90", "Gls_p90": "Goals per 90",
         "Crs_p90": "Crosses per 90", "G+A_p90": "Goals + assists per 90", "xA_p90": "Expected assists (xA) per 90",
         "pos": "Position", "league": "League", "KP_p90": "Key passes per 90", "SCA_p90": "Shot-creating actions per 90"}


def title(ax, t, s):
    fig = ax.figure
    fig.text(0.035, 0.965, t, fontsize=17, fontweight=600, color=INK, va="top")
    fig.text(0.035, 0.965 - 0.36 / fig.get_figheight(), s, fontsize=11.5, color=SUB, va="top")


def finish(fig, path):
    fig.tight_layout(rect=[0.01, 0, 1, 1 - 0.95 / fig.get_figheight()])
    fig.savefig(path); plt.close(fig)


def model_comparison(m):
    rows = [("Last season's G+A per 90", "baseline"), ("Last season's xG + xAG per 90", "baseline"),
            ("Gradient boosting (rich)", "model"), ("Random forest (rich)", "model"),
            ("Ridge regression (rich)", "model"), ("Ridge + forest blend (rich)", "final")]
    labels = ["Last season's rate", "xG + xAG (analyst baseline)", "Gradient boosting", "Random forest", "Ridge regression", "Ridge + forest blend"]
    mae = [m["models"][r]["test"]["MAE"] for r, _ in rows]
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    cols = [MUTED if k == "baseline" else ("#A1C9F4" if k == "model" else ACC) for _, k in rows]
    y = np.arange(len(rows))[::-1]
    ax.barh(y, mae, color=cols, height=0.56)
    for yi, v, (_, k) in zip(y, mae, rows):
        ax.text(v + 0.002, yi, f"{v:.3f}", va="center", fontsize=11.5, color=INK if k == "final" else SUB, fontweight=600 if k == "final" else 400)
    ax.set_yticks(y, labels, fontsize=11.5)
    ax.set_xlim(0, max(mae) * 1.18); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0); ax.set_xlabel("Mean absolute error · goals + assists per 90 (lower is better)")
    base = m["models"]["Last season's G+A per 90"]["test"]["MAE"]; fin = m["models"]["Ridge + forest blend (rich)"]["test"]["MAE"]
    title(ax, f"{(1 - fin / base) * 100:.0f}% less error than last season's rate", f"Held-out test set · {m['n_test']} players the model never saw · final model chosen by cross-validation")
    finish(fig, FIG / "model_comparison.png")


def pred_vs_actual(t, m):
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    lim = max(t["target"].max(), t["pred"].max()) * 1.06
    ax.plot([0, lim], [0, lim], color=MUTED, lw=1, ls=(0, (4, 4)))
    ax.scatter(t["pred"], t["target"], s=26, color=ACC, alpha=0.55, edgecolor="white", linewidth=0.6)
    for _, r in t.nlargest(4, "target").iterrows():
        ax.annotate(r["Player"], (r["pred"], r["target"]), xytext=(6, 4), textcoords="offset points", fontsize=10, color=INK)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.spines["left"].set_visible(True); ax.spines["left"].set_color(GRID)
    ax.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.set_xlabel("Predicted goals + assists per 90"); ax.set_ylabel("Actual goals + assists per 90 (2025–26)")
    f = m["models"]["Ridge + forest blend (rich)"]["test"]
    title(ax, f"Predictions track reality · R² {f['R2']:.2f}", f"Each dot is a player · ranking correlation (Spearman) {f['Spearman']:.2f}")
    finish(fig, FIG / "predicted_vs_actual.png")


def drivers(m):
    imp = [i for i in m["importance_rich"] if i["feature"] in NAMES][:8][::-1]
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    v = [i["mae_increase"] for i in imp]
    ax.barh(range(len(imp)), v, color=[ACC if k == len(imp) - 1 else "#A1C9F4" for k in range(len(imp))], height=0.56)
    ax.set_yticks(range(len(imp)), [NAMES[i["feature"]] for i in imp], fontsize=11.5); ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.set_xlabel("How much worse the model gets without this signal (MAE increase)")
    title(ax, "Shot volume predicts future output best", "Permutation importance on the held-out test set")
    finish(fig, FIG / "top_drivers.png")


def watchlist(fc):
    w = fc[fc["Age"] <= 23].head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.6, 5))
    y = np.arange(len(w))
    ax.hlines(y, w["G+A_p90"].clip(upper=w["forecast_GA_p90_2026_27"]), w["forecast_GA_p90_2026_27"].clip(lower=w["G+A_p90"]), color=GRID, lw=2)
    ax.scatter(w["G+A_p90"], y, color=MUTED, s=46, zorder=3, label="2025–26 actual")
    ax.scatter(w["forecast_GA_p90_2026_27"], y, color=ACC, s=60, zorder=4, label="2026–27 forecast")
    ax.set_yticks(y, [f"{p}  ·  {s}" for p, s in zip(w["Player"], w["Squad"])], fontsize=11); ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.set_xlabel("Goals + assists per 90")
    ax.legend(frameon=False, loc="lower right", fontsize=10.5)
    title(ax, "Under-24 watchlist for 2026–27", "Portable model on 2025–26 stats · forecasts pull extreme seasons toward the mean")
    finish(fig, FIG / "u24_watchlist.png")


def shortlist(fc, n=25):
    """Top forecasts per position plus the top under-24s, for the website's scout view."""
    parts = [fc[fc["pos"] == p].head(n) for p in ("FW", "MF", "DF")] + [fc[fc["Age"] <= 23].head(n)]
    return pd.concat(parts).drop_duplicates(["Player", "Squad"]).sort_values("forecast_GA_p90_2026_27", ascending=False)


def site_json(t, fc, m):
    f = m["models"]["Ridge + forest blend (rich)"]["test"]; b = m["models"]["Last season's G+A per 90"]["test"]
    data = {
        "metrics": {"r2": round(f["R2"], 3), "mae": round(f["MAE"], 3), "spearman": round(f["Spearman"], 3),
                    "error_cut_pct": round((1 - f["MAE"] / b["MAE"]) * 100), "n_players": m["n_players"], "n_test": m["n_test"],
                    "features": m["features"]["rich"], "forecast_rows": m["forecast_rows"]},
        "test": [{"p": r.Player, "s": r.next_Squad, "pos": r.pos, "pred": round(r.pred, 3), "act": round(r.target, 3)} for r in t.itertuples()],
        "forecast": [{"p": r.Player, "s": r.Squad, "pos": r.pos, "age": int(r.Age) if r.Age == r.Age else None,
                      "now": round(r._8, 3), "next": round(r.forecast_GA_p90_2026_27, 3)} for r in shortlist(fc).itertuples()],
    }
    json.dump(data, open(OUT / "site.json", "w"), ensure_ascii=False, separators=(",", ":"))


if __name__ == "__main__":
    m = json.load(open(OUT / "metrics.json"))
    t = pd.read_csv(OUT / "test_predictions_2025_26.csv")
    fc = pd.read_csv(OUT / "forecast_2026_27.csv")
    model_comparison(m); pred_vs_actual(t, m); drivers(m); watchlist(fc); site_json(t, fc, m)
    print("figures + site.json written")
