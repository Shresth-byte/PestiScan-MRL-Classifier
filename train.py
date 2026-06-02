"""
train.py
--------
Trains a regularised (L1) Logistic Regression to predict MRL exceedance.
Handles severe class imbalance with class_weight='balanced'.
Saves the model artefact and a JSON metrics report.
"""

import json
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    average_precision_score, roc_curve, precision_recall_curve,
    f1_score, matthews_corrcoef,
)

from data_pipeline import build_dataset

warnings.filterwarnings("ignore")

BASE = Path(__file__).parent
MODELS_DIR = BASE / "models"
MODELS_DIR.mkdir(exist_ok=True)
STATIC_DIR = BASE / "static"

# ── Colour palette (matches the UI) ────────────────────────────────────────
PALETTE = {
    "bg": "#0d1117",
    "surface": "#161b22",
    "accent": "#58a6ff",
    "danger": "#f85149",
    "success": "#3fb950",
    "text": "#c9d1d9",
    "subtle": "#8b949e",
}


def set_dark_style():
    plt.rcParams.update({
        "figure.facecolor": PALETTE["surface"],
        "axes.facecolor": PALETTE["surface"],
        "axes.edgecolor": PALETTE["subtle"],
        "axes.labelcolor": PALETTE["text"],
        "text.color": PALETTE["text"],
        "xtick.color": PALETTE["subtle"],
        "ytick.color": PALETTE["subtle"],
        "grid.color": "#21262d",
        "grid.linewidth": 0.6,
        "font.family": "monospace",
    })


def train():
    print("=" * 60)
    print("  PESTICIDE MRL EXCEEDANCE — L1 LOGISTIC REGRESSION TRAINER")
    print("=" * 60)

    # ── Load data ───────────────────────────────────────────────────────────
    print("\n[1/6] Loading & engineering features …")
    df, feature_cols = build_dataset()
    X = df[feature_cols].values
    y = df["exceed_mrl"].values

    print(f"      Total samples : {len(y):,}")
    print(f"      Positives     : {y.sum():,}  ({y.mean()*100:.2f} %)")
    print(f"      Features      : {len(feature_cols)}")

    # ── Train / test split ──────────────────────────────────────────────────
    print("\n[2/6] Splitting 80 / 20 (stratified) …")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ── Pipeline: scaler + L1 logistic regression ───────────────────────────
    print("\n[3/6] Building L1-regularised pipeline …")
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            penalty="l1",
            solver="saga",       # supports L1 natively
            C=0.1,               # strong regularisation → feature selection
            class_weight="balanced",
            max_iter=2000,
            random_state=42,
            tol=1e-4,
        )),
    ])

    # ── Cross-validation ────────────────────────────────────────────────────
    print("\n[4/6] 5-fold stratified cross-validation …")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_roc = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc")
    cv_pr  = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="average_precision")
    print(f"      ROC-AUC   : {cv_roc.mean():.4f} ± {cv_roc.std():.4f}")
    print(f"      PR-AUC    : {cv_pr.mean():.4f} ± {cv_pr.std():.4f}")

    # ── Fit on training set ─────────────────────────────────────────────────
    print("\n[5/6] Fitting final model …")
    pipeline.fit(X_train, y_train)

    # ── Evaluation ──────────────────────────────────────────────────────────
    print("\n[6/6] Evaluating on hold-out test set …")
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc  = average_precision_score(y_test, y_prob)
    mcc     = matthews_corrcoef(y_test, y_pred)
    f1      = f1_score(y_test, y_pred)

    print(f"\n  ROC-AUC   : {roc_auc:.4f}")
    print(f"  PR-AUC    : {pr_auc:.4f}")
    print(f"  MCC       : {mcc:.4f}")
    print(f"  F1        : {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Within MRL", "Exceeds MRL"]))

    # ── Coefficient analysis (L1 feature selection) ─────────────────────────
    coef = pipeline.named_steps["clf"].coef_[0]
    nonzero = np.sum(coef != 0)
    print(f"\n  Non-zero coefficients (L1 selected): {nonzero} / {len(coef)}")

    # ── Save model ──────────────────────────────────────────────────────────
    joblib.dump(pipeline, MODELS_DIR / "pipeline.pkl")
    joblib.dump(feature_cols, MODELS_DIR / "feature_cols.pkl")

    metrics = {
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "mcc": round(mcc, 4),
        "f1": round(f1, 4),
        "cv_roc_mean": round(float(cv_roc.mean()), 4),
        "cv_roc_std": round(float(cv_roc.std()), 4),
        "cv_pr_mean": round(float(cv_pr.mean()), 4),
        "n_features_selected": int(nonzero),
        "n_features_total": int(len(coef)),
        "train_size": int(len(y_train)),
        "test_size": int(len(y_test)),
        "positive_rate": round(float(y.mean()), 5),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }
    with open(MODELS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # ── Feature importance table ────────────────────────────────────────────
    feat_df = pd.DataFrame({
        "feature": feature_cols,
        "coefficient": coef,
        "abs_coef": np.abs(coef),
    }).sort_values("abs_coef", ascending=False)
    feat_df.to_csv(MODELS_DIR / "feature_importance.csv", index=False)

    # ── Plots ────────────────────────────────────────────────────────────────
    _plot_roc_pr(y_test, y_prob, roc_auc, pr_auc)
    _plot_feature_importance(feat_df)
    _plot_confusion_matrix(confusion_matrix(y_test, y_pred))

    print("\n✅  Training complete.  Artefacts saved to ./models/")
    return metrics


def _plot_roc_pr(y_test, y_prob, roc_auc, pr_auc):
    set_dark_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor(PALETTE["surface"])

    # ROC
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    axes[0].plot(fpr, tpr, color=PALETTE["accent"], lw=2, label=f"ROC-AUC = {roc_auc:.4f}")
    axes[0].plot([0, 1], [0, 1], "--", color=PALETTE["subtle"], lw=1)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curve", fontweight="bold", color=PALETTE["accent"])
    axes[0].legend(facecolor=PALETTE["bg"], edgecolor=PALETTE["subtle"])
    axes[0].grid(True, alpha=0.3)

    # Precision-Recall
    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    axes[1].plot(rec, prec, color=PALETTE["danger"], lw=2, label=f"PR-AUC = {pr_auc:.4f}")
    axes[1].axhline(y_test.mean(), color=PALETTE["subtle"], linestyle="--", lw=1, label="Baseline")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curve", fontweight="bold", color=PALETTE["danger"])
    axes[1].legend(facecolor=PALETTE["bg"], edgecolor=PALETTE["subtle"])
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout(pad=2)
    plt.savefig(STATIC_DIR / "roc_pr.png", dpi=120, bbox_inches="tight")
    plt.close()


def _plot_feature_importance(feat_df):
    set_dark_style()
    top = feat_df.head(15)
    colors = [PALETTE["success"] if c > 0 else PALETTE["danger"] for c in top["coefficient"]]

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor(PALETTE["surface"])
    bars = ax.barh(top["feature"][::-1], top["coefficient"][::-1], color=colors[::-1], edgecolor="none")
    ax.axvline(0, color=PALETTE["subtle"], lw=1)
    ax.set_xlabel("L1 Coefficient")
    ax.set_title("Top 15 Features by L1 Coefficient Magnitude", fontweight="bold", color=PALETTE["accent"])
    ax.grid(True, axis="x", alpha=0.3)

    pos_patch = mpatches.Patch(color=PALETTE["success"], label="Increases Risk")
    neg_patch = mpatches.Patch(color=PALETTE["danger"], label="Decreases Risk")
    ax.legend(handles=[pos_patch, neg_patch], facecolor=PALETTE["bg"], edgecolor=PALETTE["subtle"])

    plt.tight_layout()
    plt.savefig(STATIC_DIR / "feature_importance.png", dpi=120, bbox_inches="tight")
    plt.close()


def _plot_confusion_matrix(cm):
    set_dark_style()
    fig, ax = plt.subplots(figsize=(5, 4))
    fig.patch.set_facecolor(PALETTE["surface"])

    labels = [["TN", "FP"], ["FN", "TP"]]
    cmap = sns.light_palette(PALETTE["accent"], as_cmap=True)
    sns.heatmap(cm, annot=True, fmt="d", cmap=cmap, ax=ax,
                xticklabels=["Within MRL", "Exceeds MRL"],
                yticklabels=["Within MRL", "Exceeds MRL"],
                linewidths=0.5, linecolor=PALETTE["bg"])
    ax.set_xlabel("Predicted", color=PALETTE["text"])
    ax.set_ylabel("Actual", color=PALETTE["text"])
    ax.set_title("Confusion Matrix", fontweight="bold", color=PALETTE["accent"])

    for text, label_row in zip(ax.texts, labels):
        pass  # seaborn handles annotations

    plt.tight_layout()
    plt.savefig(STATIC_DIR / "confusion_matrix.png", dpi=120, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    train()
