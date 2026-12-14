import joblib
import pandas as pd
from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load saved preprocessing artifacts
SCALER_PATH = BASE_DIR / "models" / "scaler.pkl"
FEATURES_PATH = BASE_DIR / "models" / "feature_columns.pkl"

scaler = joblib.load(SCALER_PATH)
feature_columns = joblib.load(FEATURES_PATH)


def preprocess_data(customer_data):

    # Ensure correct feature order
    customer_data = customer_data[feature_columns]

    # Apply the same scaling used during training
    scaled_data = scaler.transform(customer_data)

    return scaled_data