#!/usr/bin/env python3
"""
Quick test script to verify the MMA Fight Predictor API
"""

import requests
import json
import sys

API_URL = "http://localhost:5000/api"

def test_health():
    """Test health endpoint"""
    print("🏥 Testing health endpoint...")
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        if response.status_code == 200:
            data = response.json()
            print(f"✓ API is healthy!")
            print(f"  Model: {data['model']}")
            print(f"  Accuracy: {data['accuracy']:.1%}")
            print(f"  Fighters: {data['fighters_count']}")
            return True
        else:
            print(f"✗ Health check failed: {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("✗ Could not connect to API. Make sure the server is running:")
        print("  python api.py")
        return False
    except Exception as e:
        print(f"✗ Error: {e}")
        return False

def test_fighters():
    """Test fighters endpoint"""
    print("\n👊 Testing fighters endpoint...")
    try:
        response = requests.get(f"{API_URL}/fighters", timeout=5)
        if response.status_code == 200:
            data = response.json()
            print(f"✓ Retrieved {data['count']} fighters")
            print(f"  Sample: {data['fighters'][0]['name']}")
            return True
        else:
            print(f"✗ Failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"✗ Error: {e}")
        return False

def test_prediction():
    """Test prediction endpoint"""
    print("\n🔮 Testing prediction endpoint...")
    
    test_fight = {
        "fighter1": "Jon Jones",
        "fighter2": "Israel Adesanya"
    }
    
    try:
        response = requests.post(
            f"{API_URL}/predict",
            json=test_fight,
            headers={"Content-Type": "application/json"},
            timeout=10
        )
        
        if response.status_code == 200:
            data = response.json()
            print(f"✓ Prediction successful!")
            print(f"\n  🥊 {test_fight['fighter1']} vs {test_fight['fighter2']}")
            print(f"  🏆 Winner: {data['prediction']['winner']}")
            print(f"  📊 Confidence: {data['prediction']['confidence']:.1%}")
            print(f"  📈 {data['fighter1']['name']}: {data['fighter1']['win_probability']:.1%}")
            print(f"  📈 {data['fighter2']['name']}: {data['fighter2']['win_probability']:.1%}")
            print(f"\n  Key Factors:")
            for factor in data['key_factors']:
                print(f"    • {factor}")
            return True
        else:
            print(f"✗ Prediction failed: {response.status_code}")
            print(f"  {response.text}")
            return False
    except Exception as e:
        print(f"✗ Error: {e}")
        return False

if __name__ == "__main__":
    print("=" * 60)
    print("🥊 MMA FIGHT PREDICTOR - API TEST SUITE")
    print("=" * 60)
    
    results = []
    
    # Run tests
    results.append(("Health Check", test_health()))
    results.append(("Fighters List", test_fighters()))
    results.append(("Prediction", test_prediction()))
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 TEST SUMMARY")
    print("=" * 60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status:10} {test_name}")
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! Your API is working perfectly.")
        print("\n📖 Next steps:")
        print("   1. Open index.html in your browser")
        print("   2. Select two fighters and predict!")
        sys.exit(0)
    else:
        print("\n⚠️  Some tests failed. Check the API server.")
        sys.exit(1)
