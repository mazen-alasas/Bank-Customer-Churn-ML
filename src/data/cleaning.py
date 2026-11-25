import pandas as pd
from pathlib import Path

RAW = Path("data/raw")
OUT = Path("data/processed")
OUT.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(RAW / "train.csv")
test = pd.read_csv(RAW / "test.csv")

cols_to_drop = ["id", "CustomerId", "Surname"]
train = train.drop(columns=cols_to_drop)
test = test.drop(columns=cols_to_drop)

print("duplicates in train after dropping IDs:", train.duplicated().sum())
train = train.drop_duplicates()
print("train shape after dedup:", train.shape)

for col in ["HasCrCard", "IsActiveMember"]:
    train[col] = train[col].astype(int)
    test[col] = test[col].astype(int)

train.to_csv(OUT / "train_clean.csv", index=False)
test.to_csv(OUT / "test_clean.csv", index=False)
print("saved train:", train.shape, "test:", test.shape)
