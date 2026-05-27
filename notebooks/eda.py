import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv("data/hospital_data.csv")

# Remove columns
columns_to_drop = [
    "encounter_id",
    "patient_nbr",
    "weight",
    "payer_code",
    "medical_specialty"
]

df.drop(columns=columns_to_drop, inplace=True)

# Replace ? with missing values
df.replace("?", pd.NA, inplace=True)

# Fill missing values
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].fillna(df[col].mode()[0])

# Label Encoding
encoder = LabelEncoder()

for col in df.select_dtypes(include="object").columns:
    df[col] = encoder.fit_transform(df[col])

print(df.head())