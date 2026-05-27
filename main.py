import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

print("Loading dataset...")

# Load dataset
df = pd.read_csv("data/hospital_data.csv")

# Replace ? with missing values
df.replace("?", pd.NA, inplace=True)

# Keep only needed columns
columns_needed = [
    "age",
    "time_in_hospital",
    "num_medications",
    "readmitted"
]

df = df[columns_needed]

# Convert age category to number
df["age"] = df["age"].astype(str)

age_map = {
    "[0-10)": 5,
    "[10-20)": 15,
    "[20-30)": 25,
    "[30-40)": 35,
    "[40-50)": 45,
    "[50-60)": 55,
    "[60-70)": 65,
    "[70-80)": 75,
    "[80-90)": 85,
    "[90-100)": 95
}

df["age"] = df["age"].map(age_map)

# Convert target
df["readmitted"] = df["readmitted"].apply(
    lambda x: 1 if x != "NO" else 0
)

# Features and target
X = df[[
    "age",
    "time_in_hospital",
    "num_medications"
]]

y = df["readmitted"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Accuracy
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy)

# Save model
with open("models/model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model saved successfully!")