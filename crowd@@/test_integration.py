import sys
import time
import threading
import requests
from flask import Flask

def verify_server():
    print("Starting server verification...")
    try:
        from server import app, socketio
        print("✅ Server module imported successfully")
        
        # Test client verification
        client = app.test_client()
        
        # 1. Test Dashboard Route
        resp = client.get('/predictiveanalysis.html')
        if resp.status_code == 200:
            print("✅ /predictiveanalysis.html is accessible")
        else:
            print(f"❌ /predictiveanalysis.html failed: {resp.status_code}")
            
        # 2. Test API Endpoint (Current Status)
        resp = client.get('/api/current-status')
        if resp.status_code == 200 and resp.is_json:
            data = resp.get_json()
            if 'total_occupancy' in data:
                print(f"✅ /api/current-status returned valid data: {data['total_occupancy']} people")
            else:
                print("❌ /api/current-status format invalid")
        else:
            print(f"❌ /api/current-status failed: {resp.status_code}")

        # 3. Test Prediction API
        resp = client.get('/api/predictions?model=lstm')
        if resp.status_code == 200 and resp.is_json:
             print("✅ /api/predictions (LSTM) works")
        else:
             print(f"❌ /api/predictions failed: {resp.status_code}")

        print("\nVerification Complete.")
        
    except ImportError as e:
        print(f"❌ Import failed: {e}")
    except Exception as e:
        print(f"❌ Verification failed: {e}")

if __name__ == "__main__":
    verify_server()
