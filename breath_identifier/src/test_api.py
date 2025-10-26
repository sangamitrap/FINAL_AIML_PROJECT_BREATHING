import requests
import json
import numpy as np
import os

# Test the API endpoints
print("Testing Flask API...")

# Test 1: Check models endpoint
try:
    response = requests.get('http://localhost:5000/check_models')
    if response.status_code == 200:
        data = response.json()
        print("✅ /check_models endpoint working")
        print(f"   Status: {data.get('status')}")
        print(f"   Missing files: {data.get('missing_files', [])}")
        print(f"   Files in output: {len(data.get('files_in_output', []))}")
    else:
        print(f"❌ /check_models endpoint failed: {response.status_code}")
except Exception as e:
    print(f"❌ /check_models endpoint error: {e}")

# Test 2: Test analysis endpoint
try:
    test_data = {
        'algorithm': 'Random Forest',
        'personName': 'Test User'
    }
    response = requests.post('http://localhost:5000/analyse',
                           headers={'Content-Type': 'application/json'},
                           data=json.dumps(test_data))
    if response.status_code == 200:
        data = response.json()
        print("✅ /analyse endpoint working")
        print(f"   Status: {data.get('status')}")
        print(f"   Algorithm: {data.get('algorithm')}")
        print(f"   Person: {data.get('personName')}")
        print(f"   Accuracy: {data.get('accuracy', 0) * 100:.2f}%")
    else:
        print(f"❌ /analyse endpoint failed: {response.status_code}")
        print(f"   Response: {response.text}")
except Exception as e:
    print(f"❌ /analyse endpoint error: {e}")

# Test 3: Check data files
print("\nChecking data files...")
OUTDIR = 'outputs'
if os.path.exists(OUTDIR):
    required_files = ['X_train.npy', 'X_test.npy', 'y_train.npy', 'y_test.npy']
    for f in required_files:
        if os.path.exists(os.path.join(OUTDIR, f)):
            print(f"✅ {f}: Found")
        else:
            print(f"❌ {f}: Missing")

    # Try to load data
    try:
        X_train = np.load(os.path.join(OUTDIR, 'X_train.npy'))
        X_test = np.load(os.path.join(OUTDIR, 'X_test.npy'))
        y_train = np.load(os.path.join(OUTDIR, 'y_train.npy'))
        y_test = np.load(os.path.join(OUTDIR, 'y_test.npy'))
        print(f"✅ Data loaded: X_train {X_train.shape}, y_train {y_train.shape}")
        print(f"   Classes: {np.unique(y_train)}")
    except Exception as e:
        print(f"❌ Data loading error: {e}")
else:
    print("❌ Outputs directory not found")
