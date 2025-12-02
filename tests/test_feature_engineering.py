import os
import pandas as pd
from src.feature_engineering import main as feature_engineering
from src.generate_data import main as generate_data

def test_feature_engineering():
    """Tests the feature engineering script."""

    # Generate data first
    generate_data()

    # Run the feature engineering script
    feature_engineering()

    # Check that the output file exists
    assert os.path.exists('data/features.csv')

    # Check the columns of the output file
    features_df = pd.read_csv('data/features.csv')

    expected_columns = [
        'user_id', 'recency', 'frequency', 'feature_use_count', 'login_count',
        'page_view_count', 'subscription_update_count', 'unique_days_active',
        'acquisition_month', 'user_age_months', 'events_last_7_days',
        'events_last_30_days', 'events_last_90_days', 'user_group', 'will_churn'
    ]

    for col in expected_columns:
        assert col in features_df.columns
