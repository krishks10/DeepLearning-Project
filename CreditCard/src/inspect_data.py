from pathlib import Path

Base_Dir = Path(__file__).resolve().parent.parent
Data_Dir = Base_Dir / "dataset"

print("Base Directory:", Base_Dir)
print("Data Directory:", Data_Dir)

for file in Data_Dir.rglob("*"):
    if file.is_file():
        print(file.relative_to(Data_Dir))