import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Load data
X_train, X_test, y_train, y_test = joblib.load(
    r"C:\Users\Ahtisham Ijaz\Desktop\MentalHealthPrediction\data\preprocessed_data.pkl"
)

# Load trained model
model = joblib.load(
    r"C:\Users\Ahtisham Ijaz\Desktop\MentalHealthPrediction\models\mental_health_model.pkl"
)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
