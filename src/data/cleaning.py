import pandas as pd

from src.config import DATA_PROCESSED, DATA_RAW

DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(DATA_RAW / "train.csv")
test = pd.read_csv(DATA_RAW / "test.csv")

cols_to_drop = ["id", "CustomerId", "Surname"]
train = train.drop(columns=cols_to_drop)
test = test.drop(columns=cols_to_drop)

print("duplicates in train after dropping IDs:", train.duplicated().sum())
train = train.drop_duplicates()
print("train shape after dedup:", train.shape)

for col in ["HasCrCard", "IsActiveMember"]:
    train[col] = train[col].astype(int)
    test[col] = test[col].astype(int)

train.to_csv(DATA_PROCESSED / "train_clean.csv", index=False)
test.to_csv(DATA_PROCESSED / "test_clean.csv", index=False)
print("saved train:", train.shape, "test:", test.shape)
