import requests
import json

print("🔍 CHECKING INTERFACES")
print("=" * 25)

# Test main page
try:
    response = requests.get('http://localhost:5000/')
    print("✅ Main page: OK")
    print(f"   Content length: {len(response.text)}")
except Exception as e:
    print(f"❌ Main page: {e}")

# Test simple interface
try:
    response = requests.get('http://localhost:5000/simple')
    print("✅ Simple interface: OK")
    print(f"   Content length: {len(response.text)}")
except Exception as e:
    print(f"❌ Simple interface: {e}")

# Test API
try:
    response = requests.get('http://localhost:5000/check_models')
    if response.status_code == 200:
        data = response.json()
        print("✅ API: OK")
        print(f"   Status: {data.get('status')}")
        if data.get('missing_files'):
            print(f"   Missing: {data['missing_files']}")
        else:
            print("   All files present")
    else:
        print(f"❌ API error: {response.status_code}")
except Exception as e:
    print(f"❌ API error: {e}")

print()
print("🌐 Try these URLs:")
print("http://localhost:5000/simple  (Simple)")
print("http://localhost:5000         (Full)")
