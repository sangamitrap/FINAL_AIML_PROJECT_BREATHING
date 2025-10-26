import requests
import json

def run_analysis(algorithm, person_name):
    print(f"\n🔬 {algorithm.upper()} ANALYSIS")
    print("=" * 30)

    data = {
        'algorithm': algorithm,
        'personName': person_name
    }

    try:
        response = requests.post('http://localhost:5000/analyse',
                               headers={'Content-Type': 'application/json'},
                               data=json.dumps(data))

        if response.status_code == 200:
            result = response.json()
            print(f"👤 Person: {result['personName']}")
            print(f"🤖 Algorithm: {result['algorithm']}")
            print(f"📈 Accuracy: {result['accuracy'] * 100:.2f}%")
            return result['accuracy']
        else:
            print(f"❌ Error: {response.status_code}")
            return 0

    except Exception as e:
        print(f"❌ Error: {e}")
        return 0

print("🎯 COMPARING ALL YOUR ML ALGORITHMS")
print("=" * 40)

algorithms = ['Random Forest', 'Logistic Regression', 'SVM', 'XGBoost', 'LightGBM']
results = {}

for algo in algorithms:
    accuracy = run_analysis(algo, 'Your Complete Analysis')
    results[algo] = accuracy

print("\n🏆 ALGORITHM PERFORMANCE RANKING:")
print("=" * 40)
for algo, acc in sorted(results.items(), key=lambda x: x[1], reverse=True):
    print(f"{algo}: {acc * 100:.2f}%")
