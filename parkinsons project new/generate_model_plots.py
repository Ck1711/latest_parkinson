"""
Generate evaluation plots for the saved 92.72% voice model.
Uses saved model artifacts only — does not retrain or retune.
"""

import json
import os
import pickle
import warnings

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from imblearn.over_sampling import SMOTE
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = os.path.abspath(os.path.dirname(__file__))
DATA_PATH = os.path.join(ROOT, "dataset", "voice", "pd_speech_features.csv")
CONFIG_PATH = os.path.join(ROOT, "optimization_results", "best_configuration.json")
MODEL_PATH = os.path.join(ROOT, "xgboost_pd_speech.pkl")
SCALER_PATH = os.path.join(ROOT, "scaler.pkl")
FEATURES_PATH = os.path.join(ROOT, "selected_features.pkl")
PLOTS_DIR = os.path.join(ROOT, "plots")
RANDOM_STATE = 42


def load_data():
    with open(CONFIG_PATH, encoding="utf-8") as f:
        cfg = json.load(f)

    df = pd.read_csv(DATA_PATH, header=1)
    df.columns = df.columns.astype(str).str.strip()
    df = df.drop(columns=["id"], errors="ignore")

    feature_cols = [c for c in df.columns if c != "class"]
    df[feature_cols] = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    df[feature_cols] = SimpleImputer(strategy="median").fit_transform(df[feature_cols])
    df = df.drop_duplicates().reset_index(drop=True)

    from sklearn.model_selection import train_test_split

    X = df.drop(columns=["class"])
    y = df["class"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    selector = VarianceThreshold(1e-5)
    selector.fit(X_train)
    retained = X_train.columns[selector.get_support()].tolist()
    X_train = X_train[retained].copy()
    X_test = X_test[retained].copy()

    corr = X_train.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    drop_cols = [c for c in upper.columns if any(upper[c] > 0.95)]
    keep = [c for c in retained if c not in drop_cols]
    X_train = X_train[keep]
    X_test = X_test[keep]

    features = cfg["features_list"]
    with open(FEATURES_PATH, "rb") as f:
        saved_features = pickle.load(f)
    if saved_features != features:
        features = saved_features

    X_train_sel = X_train[features]
    X_test_sel = X_test[features]

    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    X_train_scaled = scaler.transform(X_train_sel)
    X_test_scaled = scaler.transform(X_test_sel)

    return cfg, X_train_scaled, X_test_scaled, y_train.values, y_test.values, features


def load_model():
    with open(MODEL_PATH, "rb") as f:
        saved = pickle.load(f)
    return saved["model"], saved["threshold"]


def plot_accuracy_comparison(training_acc, cv_acc_mean, cv_acc_std, validation_acc, out_dir):
    stages = ["Training", "CV Mean", "Validation"]
    accuracies = [training_acc, cv_acc_mean, validation_acc]
    errors = [0, cv_acc_std, 0]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    plt.figure(figsize=(10, 6))
    bars = plt.bar(stages, accuracies, yerr=errors, capsize=5, color=colors, alpha=0.85, edgecolor="black")
    for bar, acc in zip(bars, accuracies):
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{acc:.2%}",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=12,
        )

    plt.axhline(0.90, color="#d62728", linestyle="--", linewidth=1.5, label="90% target")
    plt.ylabel("Accuracy", fontsize=12, fontweight="bold")
    plt.title("Voice Model Accuracy (92.72% Validation)", fontsize=14, fontweight="bold")
    plt.ylim(0.75, 1.02)
    plt.legend(loc="lower right")
    plt.grid(axis="y", alpha=0.3, linestyle="--")
    plt.tight_layout()

    path = os.path.join(out_dir, "accuracy_comparison.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    return path


def plot_confusion_matrix_heatmap(y_true, y_pred, out_dir):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=True,
        xticklabels=["Healthy", "Parkinson's"],
        yticklabels=["Healthy", "Parkinson's"],
        annot_kws={"fontsize": 14, "fontweight": "bold"},
        cbar_kws={"label": "Count"},
    )
    plt.ylabel("True Label", fontsize=12, fontweight="bold")
    plt.xlabel("Predicted Label", fontsize=12, fontweight="bold")
    plt.title("Confusion Matrix - Validation Set (92.72% Accuracy)", fontsize=14, fontweight="bold")
    plt.tight_layout()

    path = os.path.join(out_dir, "confusion_matrix.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    return path


def plot_roc_curve(y_true, y_score, out_dir):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Random")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontsize=12, fontweight="bold")
    plt.ylabel("True Positive Rate", fontsize=12, fontweight="bold")
    plt.title("ROC Curve - Validation Set (92.72% Model)", fontsize=14, fontweight="bold")
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    path = os.path.join(out_dir, "test_roc_curve.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    return path


def plot_shap_summary(model, X_test_scaled, feature_names, out_dir):
    X_df = pd.DataFrame(X_test_scaled, columns=feature_names)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_df)

    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_df, show=False, max_display=20)
    plt.title("SHAP Feature Importance - Voice Model (92.72%)", fontsize=14, fontweight="bold", pad=12)
    plt.tight_layout()

    path = os.path.join(out_dir, "shap_summary.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    return path


def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)
    cfg, X_train, X_test, y_train, y_test, features = load_data()
    model, threshold = load_model()

    proba = model.predict_proba(X_test)[:, 1]
    y_pred = (proba >= threshold).astype(int)

    validation_acc = accuracy_score(y_test, y_pred)
    saved_acc = cfg["accuracy"]
    if abs(validation_acc - saved_acc) > 0.005:
        raise RuntimeError(
            f"Loaded model accuracy {validation_acc:.4f} differs from saved {saved_acc:.4f}. "
            "Aborting to avoid changing the 92.72% result."
        )

    train_pred = model.predict(X_train)
    training_acc = accuracy_score(y_train, train_pred)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)

    acc_path = plot_accuracy_comparison(
        training_acc, cv_scores.mean(), cv_scores.std(), validation_acc, PLOTS_DIR
    )
    cm_path = plot_confusion_matrix_heatmap(y_test, y_pred, PLOTS_DIR)
    roc_path = plot_roc_curve(y_test, proba, PLOTS_DIR)
    shap_path = plot_shap_summary(model, X_test, features, PLOTS_DIR)

    importance_df = pd.DataFrame(
        {"feature": features, "importance": model.feature_importances_}
    ).sort_values("importance", ascending=False)
    importance_df.to_csv(os.path.join(PLOTS_DIR, "feature_importance_ranking.csv"), index=False)

    print("=" * 60)
    print("PLOTS GENERATED (92.72% model unchanged)")
    print("=" * 60)
    print(f"Validation Accuracy: {validation_acc:.2%}")
    print(f"Precision:           {precision_score(y_test, y_pred):.2%}")
    print(f"Recall:              {recall_score(y_test, y_pred):.2%}")
    print(f"F1:                  {f1_score(y_test, y_pred):.2%}")
    print(f"ROC-AUC:             {roc_auc_score(y_test, proba):.2%}")
    print(f"Threshold:           {threshold:.3f}")
    print()
    print(f"Accuracy graph:      {acc_path}")
    print(f"Confusion matrix:    {cm_path}")
    print(f"ROC curve:           {roc_path}")
    print(f"SHAP summary:        {shap_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
