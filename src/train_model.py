import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
import optuna
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, precision_score
from imblearn.over_sampling import SMOTE
import joblib

def objective(trial, X_train, y_train, X_val, y_val):
    """Objective function for Optuna hyperparameter tuning."""

    # --- XGBoost Parameters ---
    xgb_params = {
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'n_estimators': trial.suggest_int('xgb_n_estimators', 100, 1000),
        'max_depth': trial.suggest_int('xgb_max_depth', 3, 10),
        'learning_rate': trial.suggest_float('xgb_learning_rate', 0.01, 0.3),
        'subsample': trial.suggest_float('xgb_subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('xgb_colsample_bytree', 0.5, 1.0),
    }

    # --- LightGBM Parameters ---
    lgb_params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'n_estimators': trial.suggest_int('lgb_n_estimators', 100, 1000),
        'max_depth': trial.suggest_int('lgb_max_depth', 3, 10),
        'learning_rate': trial.suggest_float('lgb_learning_rate', 0.01, 0.3),
        'subsample': trial.suggest_float('lgb_subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('lgb_colsample_bytree', 0.5, 1.0),
    }

    # --- Model Training ---
    xgb_model = xgb.XGBClassifier(**xgb_params)
    lgb_model = lgb.LGBMClassifier(**lgb_params)

    xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    lgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(50, verbose=False)])

    # --- Ensemble Prediction ---
    xgb_preds = xgb_model.predict_proba(X_val)[:, 1]
    lgb_preds = lgb_model.predict_proba(X_val)[:, 1]
    ensemble_preds = (xgb_preds + lgb_preds) / 2

    # --- Evaluation ---
    auc = roc_auc_score(y_val, ensemble_preds)

    return auc

def main():
    """Main function to run the model training and tuning pipeline."""

    print("Loading features...")
    df = pd.read_csv('data/features.csv', index_col='user_id')

    # --- Data Preparation ---
    df = pd.get_dummies(df, columns=['user_group'], drop_first=True)
    X = df.drop(['will_churn', 'acquisition_month'], axis=1)
    y = df['will_churn']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # --- SMOTE for Class Imbalance ---
    print("Applying SMOTE...")
    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

    # --- Hyperparameter Tuning with Optuna ---
    print("Starting hyperparameter tuning...")
    study = optuna.create_study(direction='maximize')
    study.optimize(lambda trial: objective(trial, X_train_resampled, y_train_resampled, X_test, y_test), n_trials=50)

    print(f"Best trial AUC: {study.best_value}")
    print("Best hyperparameters: ", study.best_params)

    # --- Train Final Model with Best Hyperparameters ---
    print("Training final model...")
    best_params = study.best_params

    xgb_final_params = {k.replace('xgb_', ''): v for k, v in best_params.items() if k.startswith('xgb_')}
    lgb_final_params = {k.replace('lgb_', ''): v for k, v in best_params.items() if k.startswith('lgb_')}

    xgb_final = xgb.XGBClassifier(objective='binary:logistic', **xgb_final_params)
    lgb_final = lgb.LGBMClassifier(objective='binary', **lgb_final_params)

    xgb_final.fit(X_train_resampled, y_train_resampled)
    lgb_final.fit(X_train_resampled, y_train_resampled)

    # --- Evaluate Final Model ---
    xgb_final_preds = xgb_final.predict_proba(X_test)[:, 1]
    lgb_final_preds = lgb_final.predict_proba(X_test)[:, 1]
    final_ensemble_preds = (xgb_final_preds + lgb_final_preds) / 2
    final_ensemble_preds_binary = (final_ensemble_preds > 0.5).astype(int)

    final_auc = roc_auc_score(y_test, final_ensemble_preds)
    final_precision = precision_score(y_test, final_ensemble_preds_binary)

    print(f"Final Model AUC: {final_auc}")
    print(f"Final Model Precision: {final_precision}")

    # --- Save the Models ---
    joblib.dump(xgb_final, 'src/xgb_model.pkl')
    joblib.dump(lgb_final, 'src/lgb_model.pkl')

    print("Models saved to src/ directory.")

if __name__ == "__main__":
    main()
