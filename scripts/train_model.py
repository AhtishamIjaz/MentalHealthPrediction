
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load preprocessed data
X_train, X_test, y_train, y_test = joblib.load(
    r"C:\Users\Ahtisham Ijaz\Desktop\MentalHealthPrediction\data\preprocessed_data.pkl"
)

# Initialize and train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print("✅ Model trained successfully!")

# Evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Save trained model
joblib.dump(model,
    r"C:\Users\Ahtisham Ijaz\Desktop\MentalHealthPrediction\models\mental_health_model.pkl")
print("💾 Model saved successfully!")
