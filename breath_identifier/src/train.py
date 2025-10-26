import numpy as np
import joblib
import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import time
from datetime import datetime

# Configuration
OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)

# Load preprocessed data
print("\n" + "="*50)
print("Loading preprocessed data...")
X_train = np.load(os.path.join(OUTDIR, "X_train.npy"))
X_test = np.load(os.path.join(OUTDIR, "X_test.npy"))
y_train = np.load(os.path.join(OUTDIR, "y_train.npy"))
y_test = np.load(os.path.join(OUTDIR, "y_test.npy"))

print(f"Training set: {X_train.shape[0]} samples, {X_train.shape[1]} features")
print(f"Test set: {X_test.shape[0]} samples")
print(f"Classes: {np.unique(y_train)}")
print("="*50)

def train_and_evaluate_models():
    models = {
        'Random Forest': RandomForestClassifier(random_state=42, n_jobs=-1),
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1),
        'SVM': SVC(random_state=42, probability=True),
        'XGBoost': XGBClassifier(random_state=42, use_label_encoder=False, 
                               eval_metric='logloss', n_jobs=-1),
        'LightGBM': LGBMClassifier(random_state=42, n_jobs=-1)
    }

    results = []
    
    for name, model in models.items():
        print("\n" + "="*70)
        print(f"Training {name}...")
        start_time = time.time()
        
        # Train model
        model.fit(X_train, y_train)
        train_time = time.time() - start_time
        
        # Make predictions
        start_pred = time.time()
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else [0]*len(y_test)
        pred_time = time.time() - start_pred
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        
        # Store results
        result = {
            'Model': name,
            'Accuracy': accuracy,
            'Precision_0': report['0']['precision'],
            'Recall_0': report['0']['recall'],
            'F1_0': report['0']['f1-score'],
            'Precision_1': report['1']['precision'],
            'Recall_1': report['1']['recall'],
            'F1_1': report['1']['f1-score'],
            'Train_Time': train_time,
            'Pred_Time': pred_time
        }
        results.append(result)
        
        # Save model
        model_path = os.path.join(OUTDIR, f"{name.lower().replace(' ', '_')}_classifier.joblib")
        joblib.dump(model, model_path)
        
        # Print summary
        print(f"\n{name} Results:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Training Time: {train_time:.2f} seconds")
        print(f"Prediction Time: {pred_time:.4f} seconds")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, zero_division=0))
        print(f"\nModel saved to {model_path}")
    
    # Save results to CSV
    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(OUTDIR, 'model_results.csv'), index=False)
    
    # Print best model
    best_model = results_df.loc[results_df['Accuracy'].idxmax()]
    print("\n" + "="*70)
    print(f"\nBest Model: {best_model['Model']} with Accuracy: {best_model['Accuracy']:.4f}")
    
    return results_df

if __name__ == "__main__":
    print("\n" + "="*50)
    print(f"Starting model training at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*50)
    
    results = train_and_evaluate_models()
    
    print("\n" + "="*50)
    print("Training completed!")
    print(f"Results saved to {os.path.join(OUTDIR, 'model_results.csv')}")
    print("="*50)