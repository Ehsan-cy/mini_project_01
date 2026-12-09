import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "creditcard.csv"

df = pd.read_csv(DATA_PATH)
#see_data
print(df.head())
print(df["Class"].value_counts())
print()
print(df["Class"].value_counts(normalize=True) * 100)

#duplicates
duplicates = df[df.duplicated(keep=False)]
print(duplicates)
print("number of duplicates: ",df.duplicated().sum())

#describe_data
print("\n","describe:\n " ,df.describe())

#missing_data
missing_counts = df.isna().sum()
print(missing_counts[missing_counts > 0].sort_values(ascending=False))

incomplete_rows = df[df.isna().any(axis=1)]
print(incomplete_rows)

#deleting_duplicates
df = df.drop_duplicates()
df = df.dropna()

#X,y
X = df.drop(columns=["Class"])
y = df["Class"].astype(int)