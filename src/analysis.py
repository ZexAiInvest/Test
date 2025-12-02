import pandas as pd
import numpy as np
import shap
import joblib
from aif360.datasets import BinaryLabelDataset
from aif360.metrics import ClassificationMetric
import dowhy
from dowhy import CausalModel
import matplotlib.pyplot as plt

def run_shap_analysis(model, X):
    """Generates and saves SHAP summary plots."""

    print("\n--- Running SHAP Analysis ---")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    # Generate and save summary plot
    plt.figure()
    shap.summary_plot(shap_values, X, show=False)
    plt.savefig('notebooks/shap_summary.png', bbox_inches='tight')
    plt.close()

    print("SHAP summary plot saved to notebooks/shap_summary.png")

def run_fairness_analysis(df, y_true, y_pred):
    """Calculates and prints fairness metrics using AIF360."""

    print("\n--- Running Fairness Analysis ---")

    # Drop non-numeric columns for AIF360
    df_numeric = df.drop('acquisition_month', axis=1)

    # Create a BinaryLabelDataset
    dataset = BinaryLabelDataset(
        df=pd.concat([df_numeric.drop('will_churn', axis=1), y_true], axis=1),
        label_names=['will_churn'],
        protected_attribute_names=['user_group_B']
    )

    # Create a dataset with predicted labels
    dataset_pred = dataset.copy()
    dataset_pred.labels = y_pred.reshape(-1, 1)

    # Define privileged and unprivileged groups
    privileged_groups = [{'user_group_B': 0}]
    unprivileged_groups = [{'user_group_B': 1}]

    # Calculate classification metric
    metric = ClassificationMetric(
        dataset,
        dataset_pred,
        unprivileged_groups=unprivileged_groups,
        privileged_groups=privileged_groups
    )

    # --- Fairness Metrics ---
    print(f"Disparate Impact: {metric.disparate_impact()}")
    print(f"Statistical Parity Difference: {metric.statistical_parity_difference()}")

def run_causal_inference(df):
    """Estimates the causal effect of a feature on churn using DoWhy."""

    print("\n--- Running Causal Inference ---")

    # Binarize the treatment variable
    median_events = df['events_last_30_days'].median()
    df['high_activity_last_30_days'] = (df['events_last_30_days'] > median_events).astype(int)

    # Define the causal model
    model = CausalModel(
        data=df,
        treatment='high_activity_last_30_days',
        outcome='will_churn',
        common_causes=['recency', 'frequency', 'user_group_B']
    )

    # Identify the causal effect
    identified_estimand = model.identify_effect()

    # Estimate the causal effect
    estimate = model.estimate_effect(
        identified_estimand,
        method_name="backdoor.propensity_score_weighting"
    )

    print("\nCausal Estimate:")
    print(estimate)

def main():
    """Main function to run all analyses."""

    print("Loading data and models...")
    df = pd.read_csv('data/features.csv', index_col='user_id')
    xgb_model = joblib.load('src/xgb_model.pkl')
    lgb_model = joblib.load('src/lgb_model.pkl')

    # --- Data Preparation ---
    df = pd.get_dummies(df, columns=['user_group'], drop_first=True)
    X = df.drop(['will_churn', 'acquisition_month'], axis=1)
    y = df['will_churn']

    # --- Model Predictions for Analysis ---
    xgb_preds = xgb_model.predict_proba(X)[:, 1]
    lgb_preds = lgb_model.predict_proba(X)[:, 1]
    ensemble_preds = (xgb_preds + lgb_preds) / 2
    ensemble_preds_binary = (ensemble_preds > 0.5).astype(int)

    # --- Run Analyses ---
    run_shap_analysis(xgb_model, X)
    run_fairness_analysis(df, y, ensemble_preds_binary)
    run_causal_inference(df)

if __name__ == "__main__":
    main()
