import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import pickle
from datetime import datetime, timedelta
import os

# Create synthetic dataset for training
np.random.seed(42)

def random_date():
    days_ago = np.random.randint(30, 600)
    return (datetime.now() - timedelta(days=days_ago)).strftime("%Y-%m-%d")

data_size = 200

ages = np.random.randint(18, 60, data_size)
last_donation_dates = [random_date() for _ in range(data_size)]

days_since = []
labels = []

for d in last_donation_dates:
    diff = (datetime.now() - datetime.strptime(d, "%Y-%m-%d")).days
    days_since.append(diff)
    labels.append(1 if diff > 90 else 0)  # Available if > 90 days

df = pd.DataFrame({
    "Age": ages,
    "Days_Since_Last_Donation": days_since,
    "Available": labels
})

# Features and labels
X = df[["Age", "Days_Since_Last_Donation"]]
y = df["Available"]

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train logistic regression model
model = LogisticRegression()
model.fit(X_scaled, y)

# Save model & scaler
MODEL_PATH = "ml/availability_model.pkl"
SCALER_PATH = "ml/scaler.pkl"

os.makedirs("ml", exist_ok=True)

with open(MODEL_PATH, "wb") as f:
    pickle.dump(model, f)

with open(SCALER_PATH, "wb") as f:
    pickle.dump(scaler, f)

print("Model training complete. Files saved:")
print(" - availability_model.pkl")
print(" - scaler.pkl")