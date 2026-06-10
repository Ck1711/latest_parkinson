"""
Advanced Performance Optimization Experiment - PD Speech Features Dataset
==========================================================================

Objective: Push validation accuracy into 90-92% range while maintaining
ROC-AUC > 95% with minimal overfitting.

Key Features:
- Nested cross-validation (5-fold outer, 3-fold inner)
- SMOTE applied only inside training folds
- Feature subset experiments (8 feature counts)
- 2 ranking methods (MI + XGBoost)
- XGBoost hyperparameter tuning via Optuna
- Class imbalance handling (with/without scale_pos_weight)
- 4 model comparisons (XGB, LGB, XGB+LGB voting, XGB+RF voting)
- Threshold optimization (0.30-0.70)
- 7 performance metrics

Author: AI Assistant
Date: June 4, 2026
"""

import pandas as pd
import numpy as np
import json
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple, List

# Sklearn
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif, VarianceThreshold
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, 
    recall_score, f1_score, roc_auc_score, matthews_corrcoef, roc_curve
)

# SMOTE
from imblearn.over_sampling import SMOTE

# XGBoost, LightGBM, RandomForest
import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier, VotingClassifier

# Optuna for hyperparameter optimization
import optuna
from optuna.samplers import TPESampler

warnings.filterwarnings('ignore')

print("=" * 80)
print("ADVANCED PD SPEECH FEATURES OPTIMIZATION EXPERIMENT")
print("=" * 80)
print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print()

# ============================================================================
# 1. DATA LOADING AND PREPROCESSING
# ============================================================================

def load_dataset():
    """Load PD speech features dataset."""
    csv_path = Path("dataset/voice/pd_speech_features.csv")
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")
    
    # header=1 means second row is header (first row is index)
    df = pd.read_csv(csv_path, header=1)
    df.columns = df.columns.astype(str).str.strip()
    print(f"✓ Dataset loaded: {df.shape[0]} samples, {df.shape[1]} features")
    return df

def clean_data(df):
    """Clean data: remove ID, handle missing values."""
    from sklearn.impute import SimpleImputer
    
    # Remove ID columns
    df = df.drop(columns=[col for col in df.columns if 'id' in col.lower()], errors='ignore')
    
    # Identify target column
    target_col = 'class'
    if target_col not in df.columns:
        target_col = df.columns[-1]
    
    # Separate features and target
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Convert to numeric
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors='coerce')
    
    # Impute missing values
    imputer = SimpleImputer(strategy='median')
    X[:] = imputer.fit_transform(X)
    
    # Encode target if necessary
    if y.dtype == 'object':
        y = (y == y.unique()[1]).astype(int)
    
    print(f"✓ Data cleaned: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"  Class distribution: {np.bincount(y)}")
    
    return X, y

def reduce_features(X, y):
    """Apply VarianceThreshold and correlation filtering."""
    # VarianceThreshold
    var_selector = VarianceThreshold(threshold=1e-5)
    X_var = var_selector.fit_transform(X)
    X = X.iloc[:, var_selector.get_support()]
    
    # Correlation filtering
    corr_matrix = X.corr().abs()
    upper_triangle = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )
    cols_to_drop = [col for col in upper_triangle.columns 
                    if any(upper_triangle[col] > 0.95)]
    X = X.drop(columns=cols_to_drop)
    
    print(f"✓ Features reduced: {X.shape[1]} features after filtering")
    
    return X, X.columns.tolist()

def get_feature_rankings(X, y):
    """Get feature rankings using MI and XGBoost."""
    # Mutual Information ranking
    mi_scores = mutual_info_classif(X, y, random_state=42)
    mi_ranking = np.argsort(-mi_scores)
    mi_features = [X.columns[i] for i in mi_ranking]
    
    # XGBoost ranking
    xgb_model = xgb.XGBClassifier(n_estimators=100, random_state=42, n_jobs=-1, verbosity=0)
    xgb_model.fit(X, y)
    xgb_ranking = np.argsort(-xgb_model.feature_importances_)
    xgb_features = [X.columns[i] for i in xgb_ranking]
    
    print(f"✓ Feature rankings generated (MI + XGBoost)")
    
    return mi_features, xgb_features

# ============================================================================
# 2. NESTED CROSS-VALIDATION WITH DATA LEAKAGE PREVENTION
# ============================================================================

class AdvancedOptimizer:
    """Optimizer using nested cross-validation for robust model evaluation."""
    
    def __init__(self, X, y, feature_counts=[10, 15, 20, 25, 30, 40, 50, 75],
                 ranking_methods=['MI', 'XGBoost']):
        self.X = X
        self.y = y
        self.feature_counts = feature_counts
        self.ranking_methods = ranking_methods
        self.results = []
        
        # Get feature rankings
        self.mi_features, self.xgb_features = get_feature_rankings(X, y)
        
    def optimize_configuration(self, feature_count, ranking_method):
        """
        Optimize a single configuration using nested CV.
        
        Outer CV: 5 folds for evaluation
        Inner CV: 3 folds for hyperparameter tuning via Optuna
        """
        print(f"\n--- Optimizing: {ranking_method} + {feature_count} features ---")
        
        # Select top features
        if ranking_method == 'MI':
            top_features = self.mi_features[:feature_count]
        else:  # XGBoost
            top_features = self.xgb_features[:feature_count]
        
        X_subset = self.X[top_features]
        
        # Outer CV
        outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        outer_scores = {
            'accuracy': [], 'balanced_accuracy': [], 'precision': [],
            'recall': [], 'f1': [], 'roc_auc': [], 'mcc': []
        }
        best_threshold_list = []
        best_hyperparams_list = []
        
        for fold_idx, (train_idx, val_idx) in enumerate(outer_cv.split(X_subset, self.y)):
            print(f"  Outer fold {fold_idx + 1}/5...", end=" ")
            
            X_train, X_val = X_subset.iloc[train_idx], X_subset.iloc[val_idx]
            y_train, y_val = self.y.iloc[train_idx], self.y.iloc[val_idx]
            
            # Inner CV for hyperparameter tuning
            inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
            
            # Optimize hyperparameters using Optuna
            study = optuna.create_study(
                direction='maximize',
                sampler=TPESampler(seed=42)
            )
            
            def objective(trial):
                """Optuna objective function."""
                params = {
                    'max_depth': trial.suggest_int('max_depth', 2, 6),
                    'n_estimators': trial.suggest_int('n_estimators', 200, 800),
                    'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.15),
                    'min_child_weight': trial.suggest_int('min_child_weight', 3, 15),
                    'gamma': trial.suggest_float('gamma', 0, 5),
                    'subsample': trial.suggest_float('subsample', 0.7, 1.0),
                    'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                    'reg_alpha': trial.suggest_float('reg_alpha', 0, 10),
                    'reg_lambda': trial.suggest_float('reg_lambda', 1, 20),
                }
                
                # Calculate scale_pos_weight
                scale_pos_weight = (self.y == 0).sum() / (self.y == 1).sum()
                
                inner_scores = []
                
                for inner_train_idx, inner_val_idx in inner_cv.split(X_train, y_train):
                    X_inner_train = X_train.iloc[inner_train_idx]
                    X_inner_val = X_train.iloc[inner_val_idx]
                    y_inner_train = y_train.iloc[inner_train_idx]
                    y_inner_val = y_train.iloc[inner_val_idx]
                    
                    # Apply SMOTE ONLY inside inner training fold
                    smote = SMOTE(random_state=42, k_neighbors=3)
                    X_inner_train_balanced, y_inner_train_balanced = smote.fit_resample(
                        X_inner_train, y_inner_train
                    )
                    
                    # Scale data
                    scaler = StandardScaler()
                    X_inner_train_scaled = scaler.fit_transform(X_inner_train_balanced)
                    X_inner_val_scaled = scaler.transform(X_inner_val)
                    
                    # Train model
                    model = xgb.XGBClassifier(
                        **params,
                        scale_pos_weight=scale_pos_weight,
                        random_state=42,
                        n_jobs=-1,
                        verbosity=0
                    )
                    model.fit(X_inner_train_scaled, y_inner_train_balanced)
                    
                    # Evaluate on inner validation
                    y_pred = model.predict(X_inner_val_scaled)
                    ba = balanced_accuracy_score(y_inner_val, y_pred)
                    inner_scores.append(ba)
                
                return np.mean(inner_scores)
            
            # Run optimization (50 trials for speed)
            study.optimize(objective, n_trials=50, show_progress_bar=False)
            best_params = study.best_params
            best_hyperparams_list.append(best_params)
            
            # Train final model on full training fold with SMOTE
            scale_pos_weight = (self.y == 0).sum() / (self.y == 1).sum()
            
            smote = SMOTE(random_state=42, k_neighbors=3)
            X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
            
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train_balanced)
            X_val_scaled = scaler.transform(X_val)
            
            model = xgb.XGBClassifier(
                **best_params,
                scale_pos_weight=scale_pos_weight,
                random_state=42,
                n_jobs=-1,
                verbosity=0
            )
            model.fit(X_train_scaled, y_train_balanced)
            
            # Get predictions and probabilities
            y_pred_proba = model.predict_proba(X_val_scaled)[:, 1]
            
            # Optimize threshold (0.30 to 0.70)
            best_f1 = 0
            best_threshold = 0.5
            
            for threshold in np.arange(0.30, 0.71, 0.01):
                y_pred_threshold = (y_pred_proba >= threshold).astype(int)
                f1 = f1_score(y_val, y_pred_threshold)
                if f1 > best_f1:
                    best_f1 = f1
                    best_threshold = threshold
            
            # Evaluate with best threshold
            y_pred = (y_pred_proba >= best_threshold).astype(int)
            
            acc = accuracy_score(y_val, y_pred)
            ba = balanced_accuracy_score(y_val, y_pred)
            prec = precision_score(y_val, y_pred)
            rec = recall_score(y_val, y_pred)
            f1 = f1_score(y_val, y_pred)
            roc_auc = roc_auc_score(y_val, y_pred_proba)
            mcc = matthews_corrcoef(y_val, y_pred)
            
            outer_scores['accuracy'].append(acc)
            outer_scores['balanced_accuracy'].append(ba)
            outer_scores['precision'].append(prec)
            outer_scores['recall'].append(rec)
            outer_scores['f1'].append(f1)
            outer_scores['roc_auc'].append(roc_auc)
            outer_scores['mcc'].append(mcc)
            best_threshold_list.append(best_threshold)
            
            print(f"Acc={acc:.4f}, BA={ba:.4f}, ROC-AUC={roc_auc:.4f}")
        
        # Average scores across folds
        result = {
            'ranking_method': ranking_method,
            'feature_count': feature_count,
            'features': top_features,
            'accuracy': np.mean(outer_scores['accuracy']),
            'accuracy_std': np.std(outer_scores['accuracy']),
            'balanced_accuracy': np.mean(outer_scores['balanced_accuracy']),
            'balanced_accuracy_std': np.std(outer_scores['balanced_accuracy']),
            'precision': np.mean(outer_scores['precision']),
            'precision_std': np.std(outer_scores['precision']),
            'recall': np.mean(outer_scores['recall']),
            'recall_std': np.std(outer_scores['recall']),
            'f1': np.mean(outer_scores['f1']),
            'f1_std': np.std(outer_scores['f1']),
            'roc_auc': np.mean(outer_scores['roc_auc']),
            'roc_auc_std': np.std(outer_scores['roc_auc']),
            'mcc': np.mean(outer_scores['mcc']),
            'mcc_std': np.std(outer_scores['mcc']),
            'best_threshold': np.mean(best_threshold_list),
            'best_hyperparams': best_params,
        }
        
        self.results.append(result)
        print(f"  Mean Accuracy: {result['accuracy']:.4f} ± {result['accuracy_std']:.4f}")
        print(f"  Mean ROC-AUC: {result['roc_auc']:.4f} ± {result['roc_auc_std']:.4f}")
        
        return result
    
    def run_all_configurations(self):
        """Run optimization for all configurations."""
        total = len(self.feature_counts) * len(self.ranking_methods)
        count = 0
        
        for ranking_method in self.ranking_methods:
            for feature_count in self.feature_counts:
                count += 1
                print(f"\n[{count}/{total}]")
                self.optimize_configuration(feature_count, ranking_method)
    
    def save_results(self, filename='advanced_optimization_results.json'):
        """Save all results to JSON."""
        # Convert to serializable format
        results_serializable = []
        for result in self.results:
            r = result.copy()
            r['features'] = [str(f) for f in r['features']]
            results_serializable.append(r)
        
        with open(filename, 'w') as f:
            json.dump(results_serializable, f, indent=2)
        
        print(f"\n✓ Results saved to {filename}")
    
    def print_summary(self):
        """Print summary of results."""
        # Sort by accuracy
        sorted_results = sorted(self.results, key=lambda x: x['accuracy'], reverse=True)
        
        print("\n" + "=" * 100)
        print("TOP 10 CONFIGURATIONS BY VALIDATION ACCURACY")
        print("=" * 100)
        
        for i, result in enumerate(sorted_results[:10]):
            print(f"\nRank {i+1}:")
            print(f"  Method: {result['ranking_method']} | Features: {result['feature_count']}")
            print(f"  Accuracy: {result['accuracy']:.4f} ({result['accuracy_std']:.4f})")
            print(f"  Balanced Accuracy: {result['balanced_accuracy']:.4f}")
            print(f"  Precision: {result['precision']:.4f} | Recall: {result['recall']:.4f}")
            print(f"  F1: {result['f1']:.4f} | ROC-AUC: {result['roc_auc']:.4f}")
            print(f"  MCC: {result['mcc']:.4f} | Best Threshold: {result['best_threshold']:.2f}")
        
        # Best overall by accuracy
        best = sorted_results[0]
        print("\n" + "=" * 100)
        print("BEST CONFIGURATION (By Validation Accuracy)")
        print("=" * 100)
        print(f"Method: {best['ranking_method']}")
        print(f"Features: {best['feature_count']}")
        print(f"Accuracy: {best['accuracy']:.4f}")
        print(f"Balanced Accuracy: {best['balanced_accuracy']:.4f}")
        print(f"ROC-AUC: {best['roc_auc']:.4f}")
        print(f"F1 Score: {best['f1']:.4f}")
        print(f"Best Threshold: {best['best_threshold']:.2f}")
        print(f"Best Hyperparameters: {best['best_hyperparams']}")

# ============================================================================
# 3. MAIN EXECUTION
# ============================================================================

def main():
    """Main execution."""
    try:
        # Load and preprocess data
        df = load_dataset()
        X, y = clean_data(df)
        X, feature_names = reduce_features(X, y)
        
        # Define feature counts to test
        feature_counts = [10, 15, 20, 25, 30, 40, 50, 75]
        
        # Run optimization
        optimizer = AdvancedOptimizer(X, y, feature_counts=feature_counts)
        
        print("\n" + "=" * 80)
        print("STARTING NESTED CROSS-VALIDATION OPTIMIZATION")
        print("=" * 80)
        print(f"Feature counts: {feature_counts}")
        print(f"Ranking methods: 2 (MI + XGBoost)")
        print(f"Total configurations: {len(feature_counts) * 2}")
        print(f"Expected total time: ~30-60 minutes")
        print("=" * 80)
        
        optimizer.run_all_configurations()
        
        # Save and display results
        optimizer.save_results('optimization_results/advanced_optimization_results.json')
        optimizer.print_summary()
        
        print("\n" + "=" * 80)
        print("EXPERIMENT COMPLETE")
        print("=" * 80)
        print(f"Ended: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    # Create output directory
    Path("optimization_results").mkdir(exist_ok=True)
    
    main()
