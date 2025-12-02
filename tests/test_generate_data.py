import os
import pandas as pd
from src.generate_data import main as generate_data

def test_generate_data():
    """Tests the data generation script."""

    # Run the data generation script
    generate_data()

    # Check that the output files exist
    assert os.path.exists('data/user_activity.csv')
    assert os.path.exists('data/user_churn.csv')

    # Check the columns of the output files
    activity_df = pd.read_csv('data/user_activity.csv')
    churn_df = pd.read_csv('data/user_churn.csv')

    assert 'user_id' in activity_df.columns
    assert 'timestamp' in activity_df.columns
    assert 'event_type' in activity_df.columns

    assert 'user_id' in churn_df.columns
    assert 'user_group' in churn_df.columns
    assert 'will_churn' in churn_df.columns
