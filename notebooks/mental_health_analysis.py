# ==============================
# Mental Health Analysis & Preprocessing (Fixed & Complete)
# ==============================

# 1️⃣ Import Libraries
# ==============================
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import joblib
import os

# ------------------------------
# 2️⃣ Load Dataset
# ------------------------------
df_path = r'C:\Users\Ahtisham Ijaz\Desktop\MentalHealthPrediction\data\Mental_Health_Dataset.csv'
df = pd.read_csv(df_path)

print("✅ Dataset loaded successfully!")
print("Dataset Shape:", df.shape)
print(df.head())

# ------------------------------
# 3️⃣ Drop unnecessary columns
# ------------------------------
if 'Timestamp' in df.columns:
    df = df.drop(columns=['Timestamp'])

# Fill missing values for 'self_employed' with mode
if 'self_employed' in df.columns:
    df['self_employed'] = df['self_employed'].fillna(df['self_employed'].mode()[0])

# ------------------------------
# 4️⃣ Exploratory Data Analysis (EDA)
# ------------------------------
print("\n📊 Dataset Info:")
print(df.info())

print("\n📈 Statistical Summary:")
print(df.describe(include='all'))

print("\n🧩 Missing Values:")
print(df.isnull().sum())

# Plot target distribution
target_col = 'treatment'
sns.countplot(x=target_col, data=df)
plt.title('Treatment Distribution')
plt.show()

# Plot categorical columns
categorical_cols = df.select_dtypes(include='object').columns.tolist()
for col in categorical_cols:
    if col != target_col:
        sns.countplot(x=col, data=df)
        plt.title(f'{col} Distribution')
        plt.xticks(rotation=45)
        plt.show()

# ------------------------------
# 5️⃣ Encode all categorical/string columns
# ------------------------------
le = LabelEncoder()
for col in df.columns:
    df[col] = le.fit_transform(df[col].astype(str))

# ------------------------------
# 6️⃣ Split features and target
# ------------------------------
X = df.drop(target_col, axis=1)
y = df[target_col]

# ------------------------------
# 7️⃣ Handle class imbalance using SMOTE
# ------------------------------
smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X, y)
print("✅ SMOTE applied. Resampled dataset shape:", X_res.shape)

# ------------------------------
# 8️⃣ Train-test split
# ------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_res, y_res, test_size=0.2, random_state=42
)

print("✅ Train/Test split completed")
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)

# ------------------------------
# 9️⃣ Save preprocessed data
# ------------------------------
save_dir = os.path.join(os.path.dirname(__file__), '../data')
os.makedirs(save_dir, exist_ok=True)
save_path = os.path.join(save_dir, 'preprocessed_data.pkl')

joblib.dump((X_train, X_test, y_train, y_test), save_path)
print(f"💾 Preprocessed data saved at: {save_path}")
