import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
import os

# Paths
OUTDIR = "outputs"
X_train = np.load(os.path.join(OUTDIR, "X_train.npy"))
X_test = np.load(os.path.join(OUTDIR, "X_test.npy"))
y_train = np.load(os.path.join(OUTDIR, "y_train.npy"))
y_test = np.load(os.path.join(OUTDIR, "y_test.npy"))


models = {
	'Random Forest': RandomForestClassifier(random_state=42),
	'Logistic Regression': LogisticRegression(max_iter=1000),
	'SVM': SVC()
}

for name, model in models.items():
	print(f"\n===== {name} =====")
	model.fit(X_train, y_train)
	y_pred = model.predict(X_test)
	print("Accuracy:", accuracy_score(y_test, y_pred))
	print("Classification Report:\n", classification_report(y_test, y_pred))
	joblib.dump(model, os.path.join(OUTDIR, f"{name.lower().replace(' ', '_')}_classifier.joblib"))
	print(f"Model saved to {{os.path.join(OUTDIR, name.lower().replace(' ', '_') + '_classifier.joblib')}}")
