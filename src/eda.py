import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def run_eda():
    """Performs exploratory data analysis on the generated data."""

    # Load the datasets
    activity_df = pd.read_csv('data/user_activity.csv')
    churn_df = pd.read_csv('data/user_churn.csv')

    # Merge the datasets
    df = pd.merge(activity_df, churn_df, on='user_id')

    # Convert timestamp to datetime
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    # --- EDA ---
    print("--- First 5 rows of the data ---")
    print(df.head())

    print("\n--- Data Info ---")
    df.info()

    print("\n--- Descriptive Statistics ---")
    print(df.describe())

    print("\n--- Missing Values ---")
    print(df.isnull().sum())

    # Churn Distribution
    plt.figure(figsize=(8, 6))
    sns.countplot(x='will_churn', data=df)
    plt.title('Churn Distribution')
    plt.savefig('notebooks/churn_distribution.png')

    # Event Distribution
    plt.figure(figsize=(10, 6))
    sns.countplot(y='event_type', data=df, order=df['event_type'].value_counts().index)
    plt.title('Event Type Distribution')
    plt.savefig('notebooks/event_distribution.png')

    # Events over time
    df.set_index('timestamp').resample('M')['event_type'].count().plot(figsize=(12, 6))
    plt.title('Events Over Time')
    plt.savefig('notebooks/events_over_time.png')

    print("\nEDA complete. Plots saved to notebooks/ directory.")

if __name__ == "__main__":
    run_eda()
