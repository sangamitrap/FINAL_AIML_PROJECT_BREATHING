#!/usr/bin/env python3
import requests
import json
import os
import numpy as np

print("=" * 50)
print("FLASK API DEBUG TEST")
print("=" * 50)

# Test 1: Check if server is accessible
print("\n1. Testing server accessibility...")
try:
    response = requests.get('http://localhost:5000/', timeout=5)
    print(f"   ✅ Server accessible: {response.status_code}")
    print(f"   Content type: {response.headers.get('content-type', 'unknown')}")
except Exception as e:
    print(f"   ❌ Server not accessible: {e}")
    exit(1)

# Test 2: Check API endpoint
print("\n2. Testing API endpoints...")
try:
    response = requests.get('http://localhost:5000/check_models', timeout=5)
    if response.status_code == 200:
        data = response.json()
        print(f"   ✅ /check_models: {data.get('status')}")
        print(f"   Missing files: {data.get('missing_files', [])}")
        print(f"   Files in output: {len(data.get('files_in_output', []))}")
    else:
        print(f"   ❌ /check_models failed: {response.status_code}")
        print(f"   Response: {response.text[:200]}")
except Exception as e:
    print(f"   ❌ /check_models error: {e}")

# Test 3: Test analysis endpoint
print("\n3. Testing analysis endpoint...")
try:
    test_data = {
        'algorithm': 'Random Forest',
        'personName': 'Test User'
    }
    response = requests.post('http://localhost:5000/analyse',
                           headers={'Content-Type': 'application/json'},
                           data=json.dumps(test_data),
                           timeout=10)
    if response.status_code == 200:
        data = response.json()
        print(f"   /analyse: {data.get('status')}")
        print(f"   Algorithm: {data.get('algorithm')}")
        print(f"   Person: {data.get('personName')}")
        print(f"   Accuracy: {data.get('accuracy', 0) * 100:.2f}%")
    else:
        print(f"   /analyse failed: {response.status_code}")
        print(f"   Response: {response.text[:200]}")
except Exception as e:
    print(f"   /analyse error: {e}")

# Test 4: Check data files
print("\n4. Checking data files...")
OUTDIR = 'outputs'
if os.path.exists(OUTDIR):
    print(f"   ✅ Outputs directory exists: {OUTDIR}")
    required_files = ['X_train.npy', 'X_test.npy', 'y_train.npy', 'y_test.npy']
    for f in required_files:
        if os.path.exists(os.path.join(OUTDIR, f)):
            print(f"   ✅ {f}")
        else:
            print(f"   ❌ {f} - MISSING")

    # Try to load data
    try:
        X_train = np.load(os.path.join(OUTDIR, 'X_train.npy'))
        X_test = np.load(os.path.join(OUTDIR, 'X_test.npy'))
        y_train = np.load(os.path.join(OUTDIR, 'y_train.npy'))
        y_test = np.load(os.path.join(OUTDIR, 'y_test.npy'))
        print(f"   ✅ Data loaded: X_train {X_train.shape}, y_train {y_train.shape}")
        print(f"   Classes: {np.unique(y_train)}")
    except Exception as e:
        print(f"   ❌ Data loading error: {e}")
else:
    print(f"   ❌ Outputs directory not found: {OUTDIR}")

print("\n" + "=" * 50)
print("DEBUG TEST COMPLETE")
print("=" * 50)
