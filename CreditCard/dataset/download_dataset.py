import kagglehub
import shutil
from pathlib import Path

path = kagglehub.dataset_download("rjmanoj/credit-card-customer-churn-prediction")
destination = Path(__file__).parent / "credit-card-customer-churn-prediction"

shutil.copytree(path, destination, dirs_exist_ok = True)
print("Path to dataset files:", destination)
