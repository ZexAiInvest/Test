import pandas as pd
import numpy as np

def get_rfm_features(df):
    """Calculates Recency, Frequency, and Monetary (Engagement) features."""

    # Set a snapshot date for recency calculation (end of the dataset + 1 day)
    snapshot_date = df['timestamp'].max() + pd.Timedelta(days=1)

    # Aggregate data at user level
    user_df = df.groupby('user_id').agg({
        'timestamp': lambda date: (snapshot_date - date.max()).days,
        'event_type': 'count'
    }).rename(columns={'timestamp': 'recency', 'event_type': 'frequency'})

    # Calculate engagement features (Monetary proxy)
    engagement_df = df.groupby('user_id')['event_type'].value_counts().unstack(fill_value=0)
    engagement_df.columns = [f'{col}_count' for col in engagement_df.columns]

    # Number of unique days active
    unique_days_active = df.groupby('user_id')['timestamp'].apply(lambda x: x.dt.date.nunique())
    unique_days_active.name = 'unique_days_active'

    # Combine all features
    rfm_df = user_df.join(engagement_df).join(unique_days_active)

    return rfm_df

def get_cohort_features(df):
    """Calculates cohort-based features."""

    # Get acquisition month for each user
    df['acquisition_month'] = df.groupby('user_id')['timestamp'].transform('min').dt.to_period('M')

    # Calculate user age in months
    df['user_age_months'] = (df['timestamp'].dt.to_period('M') - df['acquisition_month']).apply(lambda x: x.n)

    # Aggregate at user level
    cohort_df = df.groupby('user_id').agg({
        'acquisition_month': 'first',
        'user_age_months': 'max'
    })

    return cohort_df

def get_time_series_features(df):
    """Calculates time-series based features."""

    # Set a reference date for calculations
    ref_date = df['timestamp'].max()

    # Calculate events in last N days
    def events_in_last_n_days(series, n_days):
        return series[series > (ref_date - pd.Timedelta(days=n_days))].count()

    ts_features = df.groupby('user_id').agg(
        events_last_7_days=('timestamp', lambda x: events_in_last_n_days(x, 7)),
        events_last_30_days=('timestamp', lambda x: events_in_last_n_days(x, 30)),
        events_last_90_days=('timestamp', lambda x: events_in_last_n_days(x, 90))
    )

    return ts_features

def main():
    """Main function to run the feature engineering pipeline."""

    print("Loading data...")
    activity_df = pd.read_csv('data/user_activity.csv', parse_dates=['timestamp'])
    churn_df = pd.read_csv('data/user_churn.csv')

    print("Starting feature engineering...")

    # --- Feature Creation ---
    rfm_features = get_rfm_features(activity_df)
    cohort_features = get_cohort_features(activity_df)
    ts_features = get_time_series_features(activity_df)

    # --- Merge Features ---
    print("Merging features...")
    features_df = rfm_features.join(cohort_features).join(ts_features)

    # Add user_group and target variable
    final_df = features_df.join(churn_df.set_index('user_id'))

    # Convert acquisition_month to string for compatibility with models
    final_df['acquisition_month'] = final_df['acquisition_month'].astype(str)

    # Fill any potential NaNs
    final_df.fillna(0, inplace=True)

    # --- Save Features ---
    output_path = 'data/features.csv'
    final_df.to_csv(output_path)

    print(f"Feature engineering complete. Features saved to {output_path}")
    print("\n--- First 5 rows of the feature set ---")
    print(final_df.head())

if __name__ == "__main__":
    main()
