import torch
import joblib
from pathlib import Path

from model import ChurnANN
from preprocessing import preprocess_data


# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load model
MODEL_PATH = BASE_DIR / "models" / "churn_model.pth"
THRESHOLD_PATH = BASE_DIR / "models" / "threshold.pkl"

model = ChurnANN()

model.load_state_dict(
    torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
)

model.eval()

# Load prediction threshold
BEST_THRESHOLD = joblib.load(THRESHOLD_PATH)


def predict_churn(customer_data):

    scaled_data = preprocess_data(customer_data)

    input_tensor = torch.tensor(
        scaled_data,
        dtype=torch.float32
    )

    with torch.no_grad():

        output = model(input_tensor)

        probability = torch.sigmoid(output).item()

    prediction = int(probability >= BEST_THRESHOLD)

    return {
        "churn_probability": round(probability * 100, 2),
        "prediction": prediction,
        "result": "Likely to churn" if prediction == 1 else "Likely to stay"
    }