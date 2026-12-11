import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

file = "dataset/annotations/casme_apex_manifest.csv"

df = pd.read_csv(file)

# Split by subject to prevent data leakage
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(df, groups=df["subject"])
)

train = df.iloc[train_idx].copy()
test = df.iloc[test_idx].copy()

train.to_csv("dataset/annotations/train.csv", index=False)
test.to_csv("dataset/annotations/test.csv", index=False)

print("\nTRAINING DATA")
print("Images:", len(train))
print("Subjects:", sorted(train["subject"].unique()))
print(train["emotion"].value_counts())

print("\nTESTING DATA")
print("Images:", len(test))
print("Subjects:", sorted(test["subject"].unique()))
print(test["emotion"].value_counts())

print("\nTraining and testing CSV files created!")
