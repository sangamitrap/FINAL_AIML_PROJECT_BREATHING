import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import joblib

# Paths
INPUT = "../data/breath_data.csv"
OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)

# Step 1: Load dataset
df = pd.read_csv(INPUT)
print("✅ Dataset loaded:", df.shape)
print(df.head())

# Step 2: Handle missing values
df.fillna(df.mean(numeric_only=True), inplace=True)

# Step 3: Separate features (X) and target (y)
X = df.drop(columns=['label'], errors='ignore')
y = df['label'] if 'label' in df.columns else None

# Step 4: Encode labels
le = LabelEncoder()
if y is not None:
    y = le.fit_transform(y)
    joblib.dump(le, os.path.join(OUTDIR, "label_encoder.joblib"))

# Step 5: Train-test split
stratify_param = y if len(df) >= 10 else None
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=stratify_param
)

# Step 6: Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
joblib.dump(scaler, os.path.join(OUTDIR, "scaler.joblib"))

# Step 7: Save processed data
np.save(os.path.join(OUTDIR, "X_train.npy"), X_train_scaled)
np.save(os.path.join(OUTDIR, "X_test.npy"), X_test_scaled)
np.save(os.path.join(OUTDIR, "y_train.npy"), y_train)
np.save(os.path.join(OUTDIR, "y_test.npy"), y_test)

print("🎉 Preprocessing complete!")
print("Train shape:", X_train.shape, "Test shape:", X_test.shape)
