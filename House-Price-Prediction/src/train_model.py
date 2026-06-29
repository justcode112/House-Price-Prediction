 # this one shows how to train and on what data we tarin the model and save it to aimport os
import os
import joblib
import pandas as pd

from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from preprocessing import preprocess

# Load dataset
housing = fetch_california_housing()

df = pd.DataFrame(housing.data, columns=housing.feature_names)
df["Price"] = housing.target

# Preprocess the data
X_train, X_test, y_train, y_test, scaler = preprocess(df)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Create model folder
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "model")
os.makedirs(MODEL_DIR, exist_ok=True)

# Save model and scaler
joblib.dump(model, os.path.join(MODEL_DIR, "house_price_model.pkl"))
joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))

print("Training Completed Successfully!")