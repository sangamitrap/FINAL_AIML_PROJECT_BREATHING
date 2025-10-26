from flask import Flask, request, send_from_directory, jsonify, render_template
import numpy as np
import pandas as pd
import joblib
import os
import sys
import traceback
from datetime import datetime
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import json

app = Flask(__name__, static_folder='static', template_folder='templates')

# Configuration
OUTPUT_DIR = 'outputs'
MODEL_FILE = os.path.join(OUTPUT_DIR, 'logistic_regression_classifier.joblib')
SCALER_FILE = os.path.join(OUTPUT_DIR, 'scaler.joblib')
PCA_FILE = os.path.join(OUTPUT_DIR, 'pca_model.joblib')

# Load model and preprocessing objects
try:
    model = joblib.load(MODEL_FILE)
    scaler = joblib.load(SCALER_FILE)
    pca = joblib.load(PCA_FILE)
    print("✅ Model and preprocessing objects loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model or preprocessing objects: {str(e)}")
    model = None
    scaler = None
    pca = None

# Enable CORS for development
@app.after_request
def after_request(response):
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
    return response

@app.route('/simple')
def simple():
    return send_from_directory(app.static_folder, 'simple.html')

@app.route('/')
def root():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/style.css')
def style():
    return send_from_directory(app.static_folder, 'style.css')

@app.route('/check_models', methods=['GET'])
def check_models():
    """Endpoint to check if model files exist"""
    OUTDIR = os.path.join(os.path.dirname(__file__), 'outputs')
    required_files = [
        'X_train.npy', 'X_test.npy', 'y_train.npy', 'y_test.npy',
        'random_forest_classifier.joblib', 'logistic_regression_classifier.joblib',
        'svm_classifier.joblib', 'xgboost_classifier.joblib', 'lightgbm_classifier.joblib'
    ]
    
    missing_files = [f for f in required_files if not os.path.exists(os.path.join(OUTDIR, f))]
    
    return jsonify({
        'status': 'success' if not missing_files else 'error',
        'missing_files': missing_files,
        'current_directory': os.getcwd(),
        'output_directory': OUTDIR,
        'files_in_output': os.listdir(OUTDIR) if os.path.exists(OUTDIR) else []
    })

@app.route('/analyse', methods=['POST', 'OPTIONS'])
def analyse():
    if request.method == 'OPTIONS':
        # Handle preflight request
        response = jsonify({'status': 'success'})
        response.headers.add('Access-Control-Allow-Origin', '*')
        response.headers.add('Access-Control-Allow-Headers', 'Content-Type')
        return response

    try:
        # Get the absolute path to the outputs directory
        OUTDIR = os.path.join(os.path.dirname(__file__), 'outputs')
        
        # Check if output directory exists
        if not os.path.exists(OUTDIR):
            return jsonify({
                'error': 'Output directory not found',
                'path': OUTDIR,
                'current_working_directory': os.getcwd()
            }), 500
            
        # Check if required files exist
        required_files = ['X_train.npy', 'X_test.npy', 'y_train.npy', 'y_test.npy']
        missing_files = [f for f in required_files if not os.path.exists(os.path.join(OUTDIR, f))]
        
        if missing_files:
            return jsonify({
                'error': 'Required data files are missing',
                'missing_files': missing_files,
                'available_files': os.listdir(OUTDIR)
            }), 500

        # Load the data
        try:
            X_train = np.load(os.path.join(OUTDIR, 'X_train.npy'))
            X_test = np.load(os.path.join(OUTDIR, 'X_test.npy'))
            y_train = np.load(os.path.join(OUTDIR, 'y_train.npy'))
            y_test = np.load(os.path.join(OUTDIR, 'y_test.npy'))
        except Exception as e:
            return jsonify({
                'error': f'Error loading data files: {str(e)}',
                'traceback': traceback.format_exc()
            }), 500

        # Define models
        models = {
            'Random Forest': RandomForestClassifier(random_state=42),
            'Logistic Regression': LogisticRegression(max_iter=1000),
            'SVM': SVC(probability=True),
            'XGBoost': XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss'),
            'LightGBM': LGBMClassifier(random_state=42)
        }

        # Get algorithm and person name from request
        data = request.get_json()
        if not data or 'algorithm' not in data:
            return jsonify({'error': 'No algorithm specified'}), 400

        algorithm = data['algorithm']
        personName = data.get('personName', '').strip()

        # Validate inputs
        if not personName:
            return jsonify({'error': 'Person name is required'}), 400

        if algorithm not in models:
            return jsonify({
                'error': f'Algorithm "{algorithm}" is not supported. Available algorithms: {list(models.keys())}'
            }), 400

        # Train and evaluate the model
        try:
            model = models[algorithm]
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            # Calculate metrics
            acc = accuracy_score(y_test, y_pred)
            report = classification_report(y_test, y_pred, output_dict=True)

            # Format the results
            result = {
                'status': 'success',
                'personName': personName,
                'algorithm': algorithm,
                'accuracy': acc,
                'report': report,
                'predictions': y_pred.tolist(),
                'true_labels': y_test.tolist(),
                'timestamp': datetime.now().isoformat()
            }

            return jsonify(result)

        except Exception as e:
            return jsonify({
                'error': f'Failed to complete analysis with {algorithm}. Please check your data files and try again.',
                'details': str(e),
                'algorithm': algorithm,
                'personName': personName
            }), 500
            
    except Exception as e:
        return jsonify({
            'error': f'Unexpected error: {str(e)}',
            'traceback': traceback.format_exc()
        }), 500

if __name__ == '__main__':
    # Print current working directory and available files for debugging
    print(f"Current working directory: {os.getcwd()}")
    print(f"Output directory: {os.path.join(os.path.dirname(__file__), 'outputs')}")
    print("Files in current directory:", os.listdir('.'))
    
    if not os.path.exists('outputs'):
        print("WARNING: 'outputs' directory does not exist!")
    else:
        print("Files in outputs directory:", os.listdir('outputs'))
    
    # Run the app
    app.run(host='0.0.0.0', port=5000, debug=True)
