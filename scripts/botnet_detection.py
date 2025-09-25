import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print("All packages are working!")

# ===== Step 4: Load the dataset =====
df = pd.read_csv("datasets/iot23_combined_new.csv", low_memory=False)

# Display the first 5 rows
print("First 5 rows of the dataset:")
print(df.head())

# Display dataset information
print("\nDataset Information:")
print(df.info())

# ===== Step 5: Preprocessing =====

# 1. Drop unnecessary columns if they exist
cols_to_drop = ['Unnamed: 0', 'uid', 'id.orig_h', 'id.resp_h', 'history', 'conn_state', 'service']
df = df.drop(columns=[col for col in cols_to_drop if col in df.columns])

# 2. Encode protocol column if exists
if 'proto' in df.columns:
    df['proto'] = df['proto'].astype('category').cat.codes

# 3. Encode labels (target)
df['label'] = df['label'].apply(lambda x: 0 if str(x).lower() == 'normal' else 1)

# 4. Convert numeric columns with mixed types
numeric_cols = ['duration', 'orig_bytes', 'resp_bytes']
for col in numeric_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

# 5. Fill remaining missing values with 0
df = df.fillna(0)

# 6. Separate features and target
X = df.drop('label', axis=1)

# Keep only numeric features
X = X.select_dtypes(include=[np.number])

y = df['label']

print("\nFeatures shape:", X.shape)
print("Labels shape:", y.shape)

# ===== Step 6: Train/Test Split =====
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ===== Step 6d: Train Random Forest =====
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)

# ===== Step 6e: Make Predictions =====
y_pred = rf_model.predict(X_test)

# ===== Step 6f: Evaluate Model =====
acc = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {acc*100:.2f}%")

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

cr = classification_report(y_test, y_pred)
print("\nClassification Report:")
print(cr)
