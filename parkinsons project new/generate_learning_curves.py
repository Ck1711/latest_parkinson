"""
Training and validation accuracy curves for the saved 92.72% voice model.
Uses the saved model booster only — no retraining, no retuning.
"""

import json
import os
import pickle
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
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


def load_data_and_model():
    with open(CONFIG_PATH, encoding="utf-8") as f:
        cfg = json.load(f)

    df = pd.read_csv(DATA_PATH, header=1)
    df.columns = df.columns.astype(str).str.strip()
    df = df.drop(columns=["id"], errors="ignore")

    feature_cols = [c for c in df.columns if c != "class"]
    df[feature_cols] = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    df[feature_cols] = SimpleImputer(strategy="median").fit_transform(df[feature_cols])
    df = df.drop_duplicates().reset_index(drop=True)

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

    with open(FEATURES_PATH, "rb") as f:
        features = pickle.load(f)

    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)

    X_train_scaled = scaler.transform(X_train[features])
    X_test_scaled = scaler.transform(X_test[features])

    with open(MODEL_PATH, "rb") as f:
        saved = pickle.load(f)

    model = saved["model"]
    threshold = saved["threshold"]
    return cfg, model, threshold, X_train_scaled, X_test_scaled, y_train.values, y_test.values


def compute_accuracy_curves(model, threshold, X_train, X_test, y_train, y_test):
    booster = model.booster_
    n_trees = booster.num_trees()
    step = max(1, n_trees // 200)

    iterations = list(range(step, n_trees + 1, step))
    if iterations[-1] != n_trees:
        iterations.append(n_trees)

    train_accs = []
    val_accs = []

    for n in iterations:
        train_proba = booster.predict(X_train, num_iteration=n)
        val_proba = booster.predict(X_test, num_iteration=n)
        train_pred = (train_proba >= threshold).astype(int)
        val_pred = (val_proba >= threshold).astype(int)
        train_accs.append(accuracy_score(y_train, train_pred))
        val_accs.append(accuracy_score(y_test, val_pred))

    return iterations, train_accs, val_accs


def plot_training_curve(iterations, train_accs, out_dir):
    plt.figure(figsize=(10, 6))
    plt.plot(iterations, train_accs, color="#1f77b4", linewidth=2, label="Training Accuracy")
    plt.xlabel("Boosting Round (Trees)", fontsize=12, fontweight="bold")
    plt.ylabel("Accuracy", fontsize=12, fontweight="bold")
    plt.title("Training Accuracy Curve - Voice Model (92.72%)", fontsize=14, fontweight="bold")
    plt.ylim(0.75, 1.02)
    plt.grid(alpha=0.3, linestyle="--")
    plt.legend(fontsize=11)
    plt.tight_layout()

    path = os.path.join(out_dir, "training_accuracy_curve.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    return path


def plot_validation_curve(iterations, val_accs, final_acc, out_dir):
    plt.figure(figsize=(10, 6))
    plt.plot(iterations, val_accs, color="#2ca02c", linewidth=2, label="Validation Accuracy")
    plt.axhline(final_acc, color="#d62728", linestyle="--", linewidth=1.5, label=f"Final: {final_acc:.2%}")
    plt.axhline(0.90, color="#9467bd", linestyle=":", linewidth=1.5, label="90% target")
    plt.xlabel("Boosting Round (Trees)", fontsize=12, fontweight="bold")
    plt.ylabel("Accuracy", fontsize=12, fontweight="bold")
    plt.title("Validation Accuracy Curve - Voice Model (92.72%)", fontsize=14, fontweight="bold")
    plt.ylim(0.75, 1.02)
    plt.grid(alpha=0.3, linestyle="--")
    plt.legend(fontsize=11)
    plt.tight_layout()

    path = os.path.join(out_dir, "validation_accuracy_curve.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    return path


def plot_combined_curve(iterations, train_accs, val_accs, final_acc, out_dir):
    plt.figure(figsize=(10, 6))
    plt.plot(iterations, train_accs, color="#1f77b4", linewidth=2, label="Training Accuracy")
    plt.plot(iterations, val_accs, color="#2ca02c", linewidth=2, label="Validation Accuracy")
    plt.axhline(final_acc, color="#d62728", linestyle="--", linewidth=1.5, label=f"Final Validation: {final_acc:.2%}")
    plt.xlabel("Boosting Round (Trees)", fontsize=12, fontweight="bold")
    plt.ylabel("Accuracy", fontsize=12, fontweight="bold")
    plt.title("Training vs Validation Accuracy - Voice Model (92.72%)", fontsize=14, fontweight="bold")
    plt.ylim(0.75, 1.02)
    plt.grid(alpha=0.3, linestyle="--")
    plt.legend(fontsize=11, loc="lower right")
    plt.tight_layout()

    path = os.path.join(out_dir, "training_validation_accuracy_curve.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    return path


def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)
    cfg, model, threshold, X_train, X_test, y_train, y_test = load_data_and_model()

    final_proba = model.predict_proba(X_test)[:, 1]
    final_acc = accuracy_score(y_test, (final_proba >= threshold).astype(int))
    saved_acc = cfg["accuracy"]

    if abs(final_acc - saved_acc) > 0.005:
        raise RuntimeError(
            f"Saved model accuracy {final_acc:.4f} != expected {saved_acc:.4f}. "
            "Aborting to protect the 92.72% result."
        )

    iterations, train_accs, val_accs = compute_accuracy_curves(
        model, threshold, X_train, X_test, y_train, y_test
    )

    train_path = plot_training_curve(iterations, train_accs, PLOTS_DIR)
    val_path = plot_validation_curve(iterations, val_accs, final_acc, PLOTS_DIR)
    combined_path = plot_combined_curve(iterations, train_accs, val_accs, final_acc, PLOTS_DIR)

    print("=" * 60)
    print("LEARNING CURVES GENERATED (92.72% unchanged)")
    print("=" * 60)
    print(f"Final validation accuracy: {final_acc:.2%}")
    print(f"Threshold:                 {threshold:.3f}")
    print(f"Total trees in model:      {model.booster_.num_trees()}")
    print()
    print(f"Training curve:            {train_path}")
    print(f"Validation curve:          {val_path}")
    print(f"Combined curve:            {combined_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
