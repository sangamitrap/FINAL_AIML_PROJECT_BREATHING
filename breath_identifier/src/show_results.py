import requests
import json

print("🔬 RUNNING YOUR BREATH ANALYSIS...")
print("=" * 40)

# Test data
data = {
    'algorithm': 'Random Forest',
    'personName': 'Your Analysis'
}

try:
    response = requests.post('http://localhost:5000/analyse',
                           headers={'Content-Type': 'application/json'},
                           data=json.dumps(data))

    if response.status_code == 200:
        result = response.json()
        print("✅ SUCCESS!")
        print(f"👤 Person: {result['personName']}")
        print(f"🤖 Algorithm: {result['algorithm']}")
        print(f"📈 Accuracy: {result['accuracy'] * 100:.2f}%")
        print()
        print("📊 DETAILED CLASSIFICATION REPORT:")
        print("=" * 40)
        report = result['report']
        for class_name, metrics in report.items():
            if class_name != 'accuracy' and isinstance(metrics, dict):
                print(f"Class {class_name}:")
                print(f"  Precision: {metrics['precision'] * 100:.1f}%")
                print(f"  Recall: {metrics['recall'] * 100:.1f}%")
                print(f"  F1-Score: {metrics['f1-score'] * 100:.1f}%")
                print(f"  Support: {metrics['support']}")
                print()
        print(f"🎯 Overall Accuracy: {report['accuracy'] * 100:.2f}%")
    else:
        print(f"❌ Error: {response.status_code}")
        print(response.text)

except Exception as e:
    print(f"❌ Connection Error: {e}")
    print("Make sure the Flask server is running!")
