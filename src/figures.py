"""
Draws the three figures in figures/.

    python src/figures.py

Run after (or instead of) pipeline.py - it retrains the models itself so it
can plot the ROC curves.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import RANDOM_STATE, build_models, load_data  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIGDIR = ROOT / "figures"

FOCAL, MUTED, GREY, ALT = "#1B6CA8", "#9BB7CC", "#6B6B6B", "#C2541B"
SHORT = {"total sulfur dioxide": "total SO$_2$",
         "free sulfur dioxide": "free SO$_2$"}
short = lambda s: SHORT.get(s, s)


def style() -> None:
    plt.rcParams.update({
        "font.size": 11, "axes.labelsize": 11, "axes.titlesize": 11,
        "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "axes.titleweight": "normal",
        "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "savefig.dpi": 400,
        "savefig.bbox": "tight", "figure.dpi": 110,
    })


def panel_letter(ax, letter, dx=-0.18):
    ax.text(dx, 1.02, letter, transform=ax.transAxes,
            fontweight="bold", fontsize=12, va="bottom", ha="left")


def fit_everything():
    """Fit each model twice: on all rows, and on the de-duplicated rows."""
    df = load_data()
    features = [c for c in df.columns if c not in ("quality", "good")]

    def split_and_fit(frame):
        X, y = frame[features], frame["good"]
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
        fitted = {}
        for name, p in build_models().items():
            p.fit(X_tr, y_tr)
            fitted[name] = p
        return fitted, X_te, y_te

    fitted_all, X_te_all, y_te_all = split_and_fit(df)
    dd = df.drop_duplicates().reset_index(drop=True)
    fitted_dd, X_te_dd, y_te_dd = split_and_fit(dd)

    auc_all = {n: roc_auc_score(y_te_all, p.predict_proba(X_te_all)[:, 1])
               for n, p in fitted_all.items()}
    roc_dd = {}
    for n, p in fitted_dd.items():
        prob = p.predict_proba(X_te_dd)[:, 1]
        fpr, tpr, _ = roc_curve(y_te_dd, prob)
        roc_dd[n] = (fpr, tpr, roc_auc_score(y_te_dd, prob))
    return df, features, fitted_dd, X_te_dd, y_te_dd, auc_all, roc_dd


def figure_1(df, features):
    counts = df["quality"].value_counts().sort_index()
    corr = df[features + ["quality"]].corr()["quality"].drop("quality")
    corr = corr.sort_values()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ax1.bar(counts.index, counts.values,
            color=[FOCAL if q >= 7 else MUTED for q in counts.index],
            edgecolor="white", linewidth=0.6)
    for q, v in counts.items():
        ax1.text(q, v + 16, str(v), ha="center", fontsize=9, color=GREY)
    ax1.set_xlabel("Quality score (sensory panel)")
    ax1.set_ylabel("Number of wines")
    ax1.set_title("Only 14% of wines are good")
    ax1.set_ylim(0, 1080)
    ax1.legend(handles=[Patch(facecolor=FOCAL, label="good (score $\\geq$ 7)"),
                        Patch(facecolor=MUTED, label="not good")],
               loc="upper left", borderpad=0.2, labelspacing=0.3)

    ax2.barh(range(len(corr)), corr.values,
             color=[FOCAL if abs(v) > 0.2 else MUTED for v in corr.values],
             edgecolor="white", linewidth=0.6)
    ax2.set_yticks(range(len(corr)))
    ax2.set_yticklabels([short(s) for s in corr.index])
    ax2.axvline(0, color=GREY, linewidth=0.8)
    ax2.set_xlabel("Correlation with quality")
    ax2.set_title("Alcohol correlates most")
    ax2.margins(x=0.12)
    panel_letter(ax1, "a", -0.16)
    panel_letter(ax2, "b", -0.42)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig1_data_overview.png")
    plt.close(fig)


def figure_2(auc_all, roc_dd):
    colour = {"Logistic Regression": FOCAL, "Random Forest": ALT,
              "XGBoost": GREY}
    dash = {"Logistic Regression": "-", "Random Forest": "--",
            "XGBoost": ":"}
    label = {"Logistic Regression": "Logistic reg.",
             "Random Forest": "Random forest", "XGBoost": "XGBoost"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for name, (fpr, tpr, auc) in roc_dd.items():
        ax1.plot(fpr, tpr, dash[name], color=colour[name], linewidth=1.8,
                 label=f"{label[name]}  {auc:.3f}")
    ax1.plot([0, 1], [0, 1], color="#CCCCCC", linewidth=0.8, zorder=0)
    ax1.set_xlabel("False positive rate")
    ax1.set_ylabel("True positive rate")
    ax1.set_title("Logistic regression scores highest")
    ax1.set_xlim(-0.03, 1.03)
    ax1.set_ylim(-0.30, 1.05)
    ax1.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.legend(loc="lower right", borderpad=0.2, handlelength=1.5,
               labelspacing=0.25, borderaxespad=0.2)

    names = list(roc_dd)
    ypos = np.arange(len(names))[::-1]
    for y, n in zip(ypos, names):
        a, b = auc_all[n], roc_dd[n][2]
        ax2.plot([a, b], [y, y], color="#CCCCCC", linewidth=1.4, zorder=0)
        ax2.scatter([a], [y], s=46, color=MUTED, zorder=3)
        ax2.scatter([b], [y], s=46, color=FOCAL, zorder=3)
        ax2.text(a, y + 0.24, f"{a:.3f}", ha="center", fontsize=9, color=GREY)
        ax2.text(b, y - 0.40, f"{b:.3f}", ha="center", fontsize=9, color=FOCAL)
    ax2.set_yticks(ypos)
    ax2.set_yticklabels(["Logistic\nregression", "Random\nforest", "XGBoost"])
    ax2.set_xlabel("Test ROC-AUC")
    ax2.set_title("Duplicates inflate the tree models")
    ax2.set_xlim(0.845, 0.955)
    ax2.set_ylim(-0.70, 3.30)
    ax2.legend(handles=[
        Line2D([], [], marker="o", linestyle="", color=MUTED,
               label="duplicates kept"),
        Line2D([], [], marker="o", linestyle="", color=FOCAL,
               label="duplicates removed")],
        loc="upper center", borderpad=0.2, labelspacing=0.25,
        borderaxespad=0.1)
    panel_letter(ax1, "a", -0.17)
    panel_letter(ax2, "b", -0.30)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig2_model_comparison.png")
    plt.close(fig)


def figure_3(features, fitted, X_te, y_te):
    best = "Logistic Regression"
    cm = confusion_matrix(y_te, fitted[best].predict(X_te))
    importance = pd.Series(
        fitted["Random Forest"].named_steps["model"].feature_importances_,
        index=features).sort_values()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    ax1.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
    for i in range(2):
        for j in range(2):
            ax1.text(j, i, str(cm[i, j]), ha="center", va="center",
                     fontsize=13,
                     color="white" if cm[i, j] > cm.max() * 0.5 else "#1A1A1A")
    ax1.set_xticks([0, 1]); ax1.set_xticklabels(["not good", "good"])
    ax1.set_yticks([0, 1]); ax1.set_yticklabels(["not good", "good"])
    ax1.set_xlabel("Predicted"); ax1.set_ylabel("Actual")
    ax1.set_title(f"{cm[1, 1]} of {cm[1].sum()} good wines found")
    for side in ("top", "right"):
        ax1.spines[side].set_visible(True)

    ax2.barh(range(len(importance)), importance.values,
             color=[FOCAL if v > 0.1 else MUTED for v in importance.values],
             edgecolor="white", linewidth=0.6)
    ax2.set_yticks(range(len(importance)))
    ax2.set_yticklabels([short(s) for s in importance.index])
    ax2.set_xlabel("Random forest importance")
    ax2.set_title("Alcohol dominates")
    ax2.margins(x=0.10)
    panel_letter(ax1, "a", -0.26)
    panel_letter(ax2, "b", -0.42)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig3_best_model.png")
    plt.close(fig)


if __name__ == "__main__":
    style()
    FIGDIR.mkdir(exist_ok=True)
    df, features, fitted, X_te, y_te, auc_all, roc_dd = fit_everything()
    figure_1(df, features)
    figure_2(auc_all, roc_dd)
    figure_3(features, fitted, X_te, y_te)
    print(f"wrote three figures into {FIGDIR}")
