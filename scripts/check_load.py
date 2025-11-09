# scripts/check_load.py
import joblib
import os

p = r"C:\Users\Ahtisham Ijaz\Desktop\MentalHealthPrediction\data\preprocessed_data.pkl"
data = joblib.load(p)
print(type(data))
try:
    X_train, X_test, y_train, y_test = data
    print("X_train shape:", getattr(X_train, "shape", "n/a"))
    print("X_test  shape:", getattr(X_test, "shape", "n/a"))
    print("y_train shape:", getattr(y_train, "shape", "n/a"))
    print("y_test  shape:", getattr(y_test, "shape", "n/a"))
except Exception as e:
    print("Could not unpack data:", e)
    print("Data repr:", repr(data)[:200])
