from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from pydantic import BaseModel
import pandas as pd
import joblib
import os

# -----------------------------
# Initialize FastAPI
# -----------------------------
app = FastAPI(title="Iranian Churn Prediction API")

# -----------------------------
# Load Model
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, '..', 'models', 'iranian_churn_best.pkl')

try:
    model = joblib.load(MODEL_PATH)
    print("Model loaded successfully")
except Exception as e:
    print("Error loading model:", e)
    model = None

# -----------------------------
# Serve Frontend
# -----------------------------
FRONTEND_DIR = os.path.join(BASE_DIR, '..', 'frontend')
app.mount("/app", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")

# Redirect root to login page
@app.get("/")
def root():
    return RedirectResponse(url="/app/login.html")

# -----------------------------
# Enable CORS (for frontend JS calls)
# -----------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # or ["http://localhost:8000"] in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# Prediction Model
# -----------------------------
class RequestData(BaseModel):
    Call__Failure: float
    Complains: float
    Subscription__Length: float
    Charge__Amount: float
    Seconds_of_Use: float
    Frequency_of_use: float
    Frequency_of_SMS: float
    Distinct_Called_Numbers: float
    Age: float
    Customer_Value: float
    Age_Group: str
    Tariff_Plan: str
    Status: str

@app.post("/predict")
def predict(data: RequestData):
    if model is None:
        return {"error": "Model not loaded"}

    # Convert request to DataFrame
    X = pd.DataFrame([data.dict()])

    # Rename columns to match model training
    X.rename(columns={
        'Call__Failure': 'Call  Failure',
        'Subscription__Length': 'Subscription  Length',
        'Charge__Amount': 'Charge  Amount',
        'Seconds_of_Use': 'Seconds of Use',
        'Frequency_of_use': 'Frequency of use',
        'Frequency_of_SMS': 'Frequency of SMS',
        'Distinct_Called_Numbers': 'Distinct Called Numbers',
        'Age_Group': 'Age Group',
        'Tariff_Plan': 'Tariff Plan',
        'Customer_Value': 'Customer Value'
    }, inplace=True)

    # Add missing columns with defaults
    try:
        expected_cols = model.named_steps['preproc'].feature_names_in_
        for col in expected_cols:
            if col not in X.columns:
                # Simple default: numeric=0, string='Unknown'
                X[col] = 0
    except Exception as e:
        return {"error": f"Feature alignment error: {e}"}

    # Predict
    try:
        proba = model.predict_proba(X)[:, 1][0]
        pred = int(model.predict(X)[0])
        return {"prediction": pred, "probability": float(proba)}
    except Exception as e:
        return {"error": f"Prediction error: {e}"}
