import requests
import time
import threading

def check_routes():
    base_url = "http://localhost:5000"
    endpoints = [
        "/predictiveanalysis.html",
        "/climatemonitoring.html",
        "/crowdmanagement.html",
        "/crowddetection.html",
        "/heatmapview.html",
        "/alertsystem.html",
        "/analyticsdashboard.html",
        "/disasterprediction.html",
        "/api/current-status" # API check
    ]
    
    print(f"Checking routes on {base_url}...")
    
    success_count = 0
    for endpoint in endpoints:
        try:
            resp = requests.get(base_url + endpoint, timeout=2)
            if resp.status_code == 200:
                print(f"✅ {endpoint} - OK")
                success_count += 1
            else:
                print(f"❌ {endpoint} - Failed (Status: {resp.status_code})")
        except Exception as e:
            print(f"❌ {endpoint} - Error: {e}")

    if success_count == len(endpoints):
        print("\nAll routes functional!")
    else:
        print(f"\n{success_count}/{len(endpoints)} routes functional.")

if __name__ == "__main__":
    # We assume 'python server.py' is running in another terminal or background.
    # Since I cannot easily start and detach a background process that stays alive for me to query in the same script without complex handling,
    # and previous attempts to import server.py caused issues with dependencies or missing env vars,
    # I will rely on the user having started it or just checking the static serving capability logic.
    # HOWEVER, to test logic quickly without user interaction:
    from flask import Flask
    from server import app
    
    # Use test client to avoid needing a running server
    client = app.test_client()
    print("Testing routes via Flask Test Client...")
    
    routes = [
        "/predictiveanalysis.html",
        "/climatemonitoring.html",
        "/crowdmanagement.html",
        "/crowddetection.html",
        "/heatmapview.html",
        "/alertsystem.html",
        "/analyticsdashboard.html"
    ]
    
    for route in routes:
        resp = client.get(route)
        if resp.status_code == 200:
             print(f"✅ {route} served correctly")
        else:
             print(f"❌ {route} failed: {resp.status_code}")
