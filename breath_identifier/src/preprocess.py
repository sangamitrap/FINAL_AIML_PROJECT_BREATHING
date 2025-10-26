import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
import joblib

# Paths
INPUT = "../data/ai_breath_identifier_dataset.csv"
OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)

# Step 1: Load dataset
df = pd.read_csv(INPUT)
print("✅ Dataset loaded:", df.shape)
print(df.head())

# Step 2: Handle missing values
df.fillna(df.mean(numeric_only=True), inplace=True)

# Step 3: Separate features (X) and target (y)
label_col = 'Target' if 'Target' in df.columns else 'label'
X = df.drop(columns=[label_col], errors='ignore')
y = df[label_col] if label_col in df.columns else None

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

# Step 7: Apply PCA for dimensionality reduction
# First, determine the optimal number of components
def find_optimal_components(X, variance_threshold=0.95):
    pca = PCA()
    pca.fit(X)
    explained_variance_ratio = np.cumsum(pca.explained_variance_ratio_)
    n_components = np.argmax(explained_variance_ratio >= variance_threshold) + 1
    
    # Plot explained variance ratio
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(explained_variance_ratio) + 1), explained_variance_ratio, 'bo-')
    plt.axhline(y=variance_threshold, color='r', linestyle='--')
    plt.axvline(x=n_components, color='g', linestyle='--')
    plt.xlabel('Number of Components')
    plt.ylabel('Cumulative Explained Variance Ratio')
    plt.title('PCA: Explained Variance Ratio')
    plt.grid(True)
    plt.savefig(os.path.join(OUTDIR, 'pca_variance_plot.png'))
    plt.close()
    
    return n_components

# Find optimal number of components
n_components = find_optimal_components(X_train_scaled)
print(f"Optimal number of components: {n_components} (explains 95% of variance)")

# Apply PCA with optimal number of components
pca = PCA(n_components=n_components, random_state=42)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

# Save PCA model
joblib.dump(pca, os.path.join(OUTDIR, 'pca_model.joblib'))

# Step 8: Save processed data
np.save(os.path.join(OUTDIR, "X_train.npy"), X_train_pca)
np.save(os.path.join(OUTDIR, "X_test.npy"), X_test_pca)
np.save(os.path.join(OUTDIR, "y_train.npy"), y_train)
np.save(os.path.join(OUTDIR, "y_test.npy"), y_test)

# Save feature names for reference
feature_names = [f"PC{i+1}" for i in range(n_components)]
with open(os.path.join(OUTDIR, 'pca_feature_names.txt'), 'w') as f:
    f.write('\n'.join(feature_names))

print("🎉 Preprocessing complete with PCA dimensionality reduction!")
print("Train shape:", X_train.shape, "Test shape:", X_test.shape)
