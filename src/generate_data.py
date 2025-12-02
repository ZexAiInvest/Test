import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# --- Configuration ---
N_USERS = 2000
START_DATE = datetime(2023, 1, 1)
END_DATE = datetime(2024, 1, 1)
EVENT_TYPES = ['login', 'page_view', 'feature_use', 'subscription_update']
CHURN_RATE = 0.18

def generate_user_data(n_users, churn_rate):
    """Generates a DataFrame of user data with churn probabilities."""
    users = pd.DataFrame({
        'user_id': range(n_users)
    })

    # Create a synthetic protected attribute
    users['user_group'] = np.random.choice(['A', 'B'], size=n_users, p=[0.7, 0.3])

    # Introduce a slight bias for group 'B'
    churn_bias = np.where(users['user_group'] == 'B', 0.05, 0)
    base_churn_prob = np.random.beta(a=2, b=5, size=n_users) * 0.4 + np.random.uniform(0, 0.1, size=n_users)
    users['churn_probability'] = base_churn_prob + churn_bias

    users['will_churn'] = np.random.rand(n_users) < users['churn_probability']
    return users

def generate_activity_data(users, start_date, end_date, event_types):
    """Generates a DataFrame of user activity data."""
    activities = []
    for _, user in users.iterrows():
        user_id = user['user_id']
        will_churn = user['will_churn']

        user_start_date = start_date + timedelta(days=np.random.randint(0, 90))

        if will_churn:
            churn_date = user_start_date + timedelta(days=np.random.randint(30, 365))
            user_end_date = min(churn_date, end_date)
        else:
            user_end_date = end_date

        n_events = np.random.randint(10, 500)

        for _ in range(n_events):
            event_date = user_start_date + timedelta(seconds=np.random.randint(0, (user_end_date - user_start_date).total_seconds()))
            event_type = np.random.choice(event_types, p=[0.3, 0.4, 0.2, 0.1])
            activities.append([user_id, event_date, event_type])

    return pd.DataFrame(activities, columns=['user_id', 'timestamp', 'event_type'])

def main():
    """Main function to generate and save the data."""
    print("Generating user data...")
    users = generate_user_data(N_USERS, CHURN_RATE)

    print("Generating activity data...")
    activities = generate_activity_data(users, START_DATE, END_DATE, EVENT_TYPES)

    # Save the data
    activities.to_csv('data/user_activity.csv', index=False)
    users[['user_id', 'user_group', 'will_churn']].to_csv('data/user_churn.csv', index=False)

    print("Data generation complete. Files saved to data/ directory.")

if __name__ == "__main__":
    main()
