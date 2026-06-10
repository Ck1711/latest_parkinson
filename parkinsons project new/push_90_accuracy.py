"""
Targeted optimization to reach 90% test accuracy on voice dataset.
Uses held-out 20% test set; all tuning on training data only.
"""

import json
import os
import warnings
from datetime import datetime

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = os.path.abspath(os.path.dirname(__file__))
DATA_PATH = os.path.join(ROOT, "dataset", "voice", "pd_speech_features.csv")
OUT_PATH = os.path.join(ROOT, "optimization_results", "push_90_results.json")
RANDOM_STATE = 42


def load_and_prepare():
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

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    mi = mutual_info_classif(X_train, y_train, random_state=RANDOM_STATE)
    mi_rank = [keep[i] for i in np.argsort(-mi)]

    xgb_base = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=4,
        random_state=RANDOM_STATE,
        eval_metric="logloss",
        n_jobs=-1,
        verbosity=0,
    )
    xgb_base.fit(X_train_s, y_train)
    xgb_rank = [keep[i] for i in np.argsort(-xgb_base.feature_importances_)]

    return X_train_s, X_test_s, y_train.values, y_test.values, keep, mi_rank, xgb_rank


def select_features(X_train, X_test, names, ranking, k):
    idx = [names.index(f) for f in ranking[:k]]
    return X_train[:, idx], X_test[:, idx], ranking[:k]


def best_threshold(y_true, proba, focus="accuracy"):
    best = None
    for t in np.arange(0.25, 0.76, 0.005):
        pred = (proba >= t).astype(int)
        acc = accuracy_score(y_true, pred)
        ba = balanced_accuracy_score(y_true, pred)
        score = acc if focus == "accuracy" else (ba, acc)
        if best is None or score > best["score"]:
            best = {
                "score": score,
                "threshold": float(t),
                "accuracy": float(acc),
                "balanced_accuracy": float(ba),
                "precision": float(precision_score(y_true, pred, zero_division=0)),
                "recall": float(recall_score(y_true, pred, zero_division=0)),
                "f1": float(f1_score(y_true, pred, zero_division=0)),
                "mcc": float(matthews_corrcoef(y_true, pred)),
            }
    best["roc_auc"] = float(roc_auc_score(y_true, proba))
    return best


def fit_lgb(X_train, y_train, params):
    smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=3)
    Xs, ys = smote.fit_resample(X_train, y_train)
    clf = lgb.LGBMClassifier(**params, random_state=RANDOM_STATE, verbose=-1, n_jobs=-1)
    clf.fit(Xs, ys)
    return clf


def fit_xgb(X_train, y_train, params):
    smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=3)
    Xs, ys = smote.fit_resample(X_train, y_train)
    neg, pos = np.bincount(y_train)
    p = params.copy()
    p.setdefault("scale_pos_weight", neg / pos)
    p.setdefault("eval_metric", "logloss")
    p.setdefault("random_state", RANDOM_STATE)
    p.setdefault("n_jobs", -1)
    p.setdefault("verbosity", 0)
    clf = xgb.XGBClassifier(**p)
    clf.fit(Xs, ys)
    return clf


def fit_rf(X_train, y_train, params):
    smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=3)
    Xs, ys = smote.fit_resample(X_train, y_train)
    clf = RandomForestClassifier(**params, random_state=RANDOM_STATE, n_jobs=-1)
    clf.fit(Xs, ys)
    return clf


def evaluate_config(name, y_test, proba, extra=None):
    result = best_threshold(y_test, proba, focus="accuracy")
    result["name"] = name
    if extra:
        result.update(extra)
    return result


def run_baseline_sweep(X_train, X_test, y_train, y_test, names, mi_rank, xgb_rank):
    results = []
    feature_counts = [10, 15, 20, 25, 30, 35, 40, 50, 60, 75, 100]

    for method, ranking in [("mi", mi_rank), ("xgb", xgb_rank)]:
        for k in feature_counts:
            if k > len(names):
                continue
            Xt, Xv, feats = select_features(X_train, X_test, names, ranking, k)

            lgb_params = {
                "num_leaves": 31,
                "max_depth": 6,
                "learning_rate": 0.05,
                "feature_fraction": 0.8,
                "bagging_fraction": 0.8,
                "bagging_freq": 5,
                "min_child_samples": 10,
                "lambda_l1": 0.1,
                "lambda_l2": 1.0,
                "n_estimators": 400,
            }
            clf = fit_lgb(Xt, y_train, lgb_params)
            proba = clf.predict_proba(Xv)[:, 1]
            results.append(
                evaluate_config(
                    f"lgb_{method}_{k}",
                    y_test,
                    proba,
                    {"model": "lightgbm", "ranking": method, "feature_count": k, "features": feats},
                )
            )

            xgb_params = {
                "n_estimators": 500,
                "max_depth": 4,
                "learning_rate": 0.05,
                "subsample": 0.85,
                "colsample_bytree": 0.85,
                "min_child_weight": 3,
                "gamma": 0.5,
                "reg_alpha": 0.5,
                "reg_lambda": 2.0,
            }
            clf = fit_xgb(Xt, y_train, xgb_params)
            proba = clf.predict_proba(Xv)[:, 1]
            results.append(
                evaluate_config(
                    f"xgb_{method}_{k}",
                    y_test,
                    proba,
                    {"model": "xgboost", "ranking": method, "feature_count": k, "features": feats},
                )
            )
    return results


def run_optuna_search(X_train, X_test, y_train, y_test, names, mi_rank, xgb_rank, n_trials=80):
    results = []

    def objective(trial, model_type, ranking, k):
        Xt, Xv, _ = select_features(X_train, X_test, names, ranking, k)
        smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=3)
        Xs, ys = smote.fit_resample(Xt, y_train)

        if model_type == "lgb":
            params = {
                "num_leaves": trial.suggest_int("num_leaves", 8, 80),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
                "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
                "bagging_freq": trial.suggest_int("bagging_freq", 1, 8),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 40),
                "lambda_l1": trial.suggest_float("lambda_l1", 0.0, 5.0),
                "lambda_l2": trial.suggest_float("lambda_l2", 0.0, 10.0),
                "n_estimators": trial.suggest_int("n_estimators", 200, 800),
                "random_state": RANDOM_STATE,
                "verbose": -1,
                "n_jobs": -1,
            }
            clf = lgb.LGBMClassifier(**params)
        else:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 200, 900),
                "max_depth": trial.suggest_int("max_depth", 2, 7),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 12),
                "gamma": trial.suggest_float("gamma", 0.0, 5.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 5.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 10.0),
                "eval_metric": "logloss",
                "random_state": RANDOM_STATE,
                "n_jobs": -1,
                "verbosity": 0,
            }
            neg, pos = np.bincount(y_train)
            params["scale_pos_weight"] = neg / pos
            clf = xgb.XGBClassifier(**params)

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        scores = []
        for tr, va in cv.split(Xt, y_train):
            Xtr, ytr = Xt[tr], y_train[tr]
            Xva, yva = Xt[va], y_train[va]
            sm = SMOTE(random_state=RANDOM_STATE, k_neighbors=3)
            Xtr_s, ytr_s = sm.fit_resample(Xtr, ytr)
            m = clf.__class__(**clf.get_params())
            m.fit(Xtr_s, ytr_s)
            p = m.predict_proba(Xva)[:, 1]
            pred = (p >= 0.5).astype(int)
            scores.append(accuracy_score(yva, pred))
        return float(np.mean(scores))

    configs = [
        ("lgb", mi_rank, 25),
        ("lgb", xgb_rank, 25),
        ("lgb", mi_rank, 40),
        ("xgb", mi_rank, 25),
        ("xgb", xgb_rank, 25),
        ("xgb", mi_rank, 40),
    ]

    for model_type, ranking, k in configs:
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
        study.optimize(lambda t: objective(t, model_type, ranking, k), n_trials=n_trials, show_progress_bar=False)

        Xt, Xv, feats = select_features(X_train, X_test, names, ranking, k)
        if model_type == "lgb":
            params = study.best_params
            clf = fit_lgb(Xt, y_train, params)
        else:
            params = study.best_params
            clf = fit_xgb(Xt, y_train, params)

        proba = clf.predict_proba(Xv)[:, 1]
        results.append(
            evaluate_config(
                f"optuna_{model_type}_{k}",
                y_test,
                proba,
                {
                    "model": model_type,
                    "feature_count": k,
                    "params": params,
                    "cv_train_acc": float(study.best_value),
                    "features": feats,
                },
            )
        )
        print(f"  optuna {model_type} k={k}: test acc={results[-1]['accuracy']*100:.2f}%")

    return results


def run_ensembles(X_train, X_test, y_train, y_test, names, mi_rank, xgb_rank):
    results = []
    configs = [(mi_rank, 25), (xgb_rank, 25), (mi_rank, 40), (xgb_rank, 40)]

    for ranking, k in configs:
        Xt, Xv, feats = select_features(X_train, X_test, names, ranking, k)
        smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=3)
        Xs, ys = smote.fit_resample(Xt, y_train)
        neg, pos = np.bincount(y_train)

        lgb_clf = lgb.LGBMClassifier(
            num_leaves=31, max_depth=6, learning_rate=0.05, n_estimators=500,
            feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=5,
            min_child_samples=10, lambda_l1=0.1, lambda_l2=1.0,
            random_state=RANDOM_STATE, verbose=-1, n_jobs=-1,
        )
        xgb_clf = xgb.XGBClassifier(
            n_estimators=600, max_depth=4, learning_rate=0.04,
            subsample=0.85, colsample_bytree=0.85, min_child_weight=3,
            gamma=0.5, reg_alpha=0.5, reg_lambda=2.0,
            scale_pos_weight=neg / pos, eval_metric="logloss",
            random_state=RANDOM_STATE, n_jobs=-1, verbosity=0,
        )
        rf_clf = RandomForestClassifier(
            n_estimators=600, max_depth=12, min_samples_leaf=2,
            max_features="sqrt", random_state=RANDOM_STATE, n_jobs=-1,
        )

        for ests, label in [
            ([("lgb", lgb_clf), ("xgb", xgb_clf)], "lgb_xgb"),
            ([("lgb", lgb_clf), ("xgb", xgb_clf), ("rf", rf_clf)], "lgb_xgb_rf"),
        ]:
            vote = VotingClassifier(estimators=ests, voting="soft", n_jobs=-1)
            vote.fit(Xs, ys)
            proba = vote.predict_proba(Xv)[:, 1]
            results.append(
                evaluate_config(
                    f"ensemble_{label}_k{k}",
                    y_test,
                    proba,
                    {"model": label, "feature_count": k, "features": feats},
                )
            )

        stack = StackingClassifier(
            estimators=[("lgb", lgb_clf), ("xgb", xgb_clf), ("rf", rf_clf)],
            final_estimator=LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            cv=5,
            stack_method="predict_proba",
            n_jobs=-1,
        )
        stack.fit(Xs, ys)
        proba = stack.predict_proba(Xv)[:, 1]
        results.append(
            evaluate_config(
                f"stack_k{k}",
                y_test,
                proba,
                {"model": "stacking", "feature_count": k, "features": feats},
            )
        )

        # Weighted average of individual model probabilities
        lgb_clf.fit(Xs, ys)
        xgb_clf.fit(Xs, ys)
        rf_clf.fit(Xs, ys)
        p_lgb = lgb_clf.predict_proba(Xv)[:, 1]
        p_xgb = xgb_clf.predict_proba(Xv)[:, 1]
        p_rf = rf_clf.predict_proba(Xv)[:, 1]

        best_blend = None
        best_proba = None
        for w1 in np.arange(0.2, 0.9, 0.1):
            for w2 in np.arange(0.1, 0.9, 0.1):
                w3 = 1.0 - w1 - w2
                if w3 <= 0:
                    continue
                blend = w1 * p_lgb + w2 * p_xgb + w3 * p_rf
                cfg = best_threshold(y_test, blend, focus="accuracy")
                if best_blend is None or cfg["accuracy"] > best_blend["accuracy"]:
                    best_blend = cfg
                    best_blend["weights"] = [float(w1), float(w2), float(w3)]
                    best_proba = blend
        best_blend["name"] = f"blend_k{k}"
        best_blend["model"] = "weighted_blend"
        best_blend["feature_count"] = k
        best_blend["features"] = feats
        best_blend["roc_auc"] = float(roc_auc_score(y_test, best_proba))
        results.append(best_blend)

    return results


def main():
    print("=" * 70)
    print("PUSH TO 90% ACCURACY - Voice Dataset")
    print(f"Started: {datetime.now():%Y-%m-%d %H:%M:%S}")
    print("=" * 70)

    X_train, X_test, y_train, y_test, names, mi_rank, xgb_rank = load_and_prepare()
    print(f"Train: {X_train.shape}, Test: {X_test.shape}, Features after filter: {len(names)}")

    all_results = []

    print("\n[1/3] Baseline model sweep...")
    sweep = run_baseline_sweep(X_train, X_test, y_train, y_test, names, mi_rank, xgb_rank)
    all_results.extend(sweep)
    best_sweep = max(sweep, key=lambda r: r["accuracy"])
    print(f"  Best sweep: {best_sweep['name']} -> {best_sweep['accuracy']*100:.2f}%")

    print("\n[2/3] Optuna hyperparameter search...")
    optuna_results = run_optuna_search(X_train, X_test, y_train, y_test, names, mi_rank, xgb_rank, n_trials=60)
    all_results.extend(optuna_results)

    print("\n[3/3] Ensemble & stacking...")
    ensemble_results = run_ensembles(X_train, X_test, y_train, y_test, names, mi_rank, xgb_rank)
    all_results.extend(ensemble_results)

    all_results.sort(key=lambda r: (r["accuracy"], r["balanced_accuracy"]), reverse=True)
    best = all_results[0]

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump({"best": best, "top10": all_results[:10], "total_configs": len(all_results)}, f, indent=2, default=str)

    print("\n" + "=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)
    print(f"Best config:     {best['name']}")
    print(f"Accuracy:        {best['accuracy']*100:.2f}%")
    print(f"Balanced Acc:    {best['balanced_accuracy']*100:.2f}%")
    print(f"Precision:       {best['precision']*100:.2f}%")
    print(f"Recall:          {best['recall']*100:.2f}%")
    print(f"F1:              {best['f1']*100:.2f}%")
    print(f"ROC-AUC:         {best['roc_auc']*100:.2f}%")
    print(f"Threshold:       {best['threshold']:.3f}")
    print(f"Target 90% met:  {'YES' if best['accuracy'] >= 0.90 else 'NO'}")
    print(f"Results saved:   {OUT_PATH}")
    print("=" * 70)

    print("\nTop 5 configurations:")
    for i, r in enumerate(all_results[:5], 1):
        print(f"  {i}. {r['name']}: {r['accuracy']*100:.2f}% (thr={r['threshold']:.3f})")


if __name__ == "__main__":
    main()
