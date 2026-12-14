import sys
from pathlib import Path
import pandas as pd

# Allow Python to find modules inside src
BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR / "src"))

from predict import predict_churn


# Example customer
new_customer = pd.DataFrame([{
    "CreditScore": 650,
    "Gender": 1,
    "Age": 42,
    "Tenure": 5,
    "Balance": 120000,
    "NumOfProducts": 2,
    "HasCrCard": 1,
    "IsActiveMember": 1,
    "EstimatedSalary": 100000,
    "Geography_France": 0,
    "Geography_Germany": 1,
    "Geography_Spain": 0
}])


result = predict_churn(new_customer)

print(result)