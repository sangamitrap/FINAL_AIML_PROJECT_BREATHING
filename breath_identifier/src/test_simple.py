import requests
import json

print("🧪 TESTING SIMPLE INTERFACE")
print("=" * 30)

# Test if simple page loads
try:
    response = requests.get('http://localhost:5000/simple')
    print("✅ Simple page loads:", response.status_code == 200)
    print("📄 HTML length:", len(response.text))
except Exception as e:
    print("❌ Simple page error:", e)

# Test API with different algorithms
algorithms = ['Random Forest', 'Logistic Regression', 'SVM', 'XGBoost', 'LightGBM']
print()
print("🎯 ALGORITHM ACCURACIES:")
print("=" * 30)

for algo in algorithms:
    try:
        data = {'algorithm': algo, 'personName': 'Test'}
        response = requests.post('http://localhost:5000/analyse',
                               headers={'Content-Type': 'application/json'},
                               data=json.dumps(data))
        if response.status_code == 200:
            result = response.json()
            print(f"{algo}: {result['accuracy'] * 100:.2f}%")
        else:
            print(f"{algo}: ERROR {response.status_code}")
    except Exception as e:
        print(f"{algo}: ERROR - {str(e)[:50]}")

print()
print("✨ Ready to use at: http://localhost:5000/simple")
