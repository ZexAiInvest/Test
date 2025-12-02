from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI()

# Load the trained models
xgb_model = joblib.load('src/xgb_model.pkl')
lgb_model = joblib.load('src/lgb_model.pkl')

class UserData(BaseModel):
    recency: int
    frequency: int
    feature_use_count: int
    login_count: int
    page_view_count: int
    subscription_update_count: int
    unique_days_active: int
    user_age_months: int
    events_last_7_days: int
    events_last_30_days: int
    events_last_90_days: int
    user_group_B: int

@app.post("/predict")
def predict_churn(user_data: UserData):
    """Predicts churn based on user data."""

    # Create a DataFrame from the input data
    df = pd.DataFrame([user_data.dict()])

    # Make predictions with the ensemble model
    xgb_preds = xgb_model.predict_proba(df)[:, 1]
    lgb_preds = lgb_model.predict_proba(df)[:, 1]
    ensemble_preds = (xgb_preds + lgb_preds) / 2

    # Return the prediction
    return {"churn_probability": float(ensemble_preds[0])}
