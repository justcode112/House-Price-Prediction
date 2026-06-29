# in machine learning prediction is very importnat for any model to run perfectly
import os
import joblib

# Get absolute path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "model")

# Load model
model = joblib.load(os.path.join(MODEL_DIR, "house_price_model.pkl"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
sample_house = [[8.3, 41, 6.2, 1.0, 900, 2.5, 37.8, -122.4]]
sample_house = scaler.transform(sample_house)
prediction = model.predict(sample_house)
print("Predicted House Price:", prediction[0])