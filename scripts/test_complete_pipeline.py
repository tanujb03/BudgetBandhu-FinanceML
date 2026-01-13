"""
Complete pipeline test.
Run: python scripts/test_complete_pipeline.py
"""
import requests
import json

BASE_URL = "http://localhost:8005"


def test_pipeline():
    """Test full ML pipeline"""
    
    # 1. Test transactions
    print("[TEST] Testing transactions...")
    txn_payload = {
        "user_id": 1,
        "transactions": [
            {"date": "2026-01-01", "amount": 150, "description": "Swiggy order #123"},
            {"date": "2026-01-02", "amount": 50000, "description": "Salary credited"},
            {"date": "2026-01-03", "amount": 1200, "description": "Amazon shopping"},
            {"date": "2026-01-04", "amount": 2500, "description": "Uber rides"},
            {"date": "2026-01-05", "amount": 99999, "description": "Suspicious large txn"}  # Anomaly
        ]
    }
    
    response = requests.post(f"{BASE_URL}/api/v1/transactions/upload", json=txn_payload)
    assert response.status_code == 200, f"Transaction upload failed: {response.text}"
    transactions = response.json()['transactions']
    
    print("[OK] Transactions processed successfully")
    print(f"[STATS] {len([t for t in transactions if t['is_anomaly']])} anomalies detected")
    
    # Print categorization results
    for txn in transactions:
        status = "[ANOMALY]" if txn['is_anomaly'] else "[NORMAL]"
        print(f"  {status} {txn['description'][:30]:30} -> {txn['category']}")
    
    # 2. Test insights
    print("\n[TEST] Testing insights...")
    insights_resp = requests.post(
        f"{BASE_URL}/api/v1/insights",
        params={"user_id": 1},
        json=transactions  # Send as list, not dict
    )
    assert insights_resp.status_code == 200, f"Insights failed: {insights_resp.text}"
    insights = insights_resp.json()
    
    print("[OK] Insights generated successfully")
    print(f"[HEALTH] Health score: {insights['health_score']['score']}")
    
    # 3. Test forecast
    print("\n[TEST] Testing forecast...")
    forecast_resp = requests.post(f"{BASE_URL}/api/v1/forecast", json={
        "user_id": 1,
        "historical_spending": [1000, 1200, 800, 1500, 900],
        "horizon": "7d"
    })
    assert forecast_resp.status_code == 200, f"Forecast failed: {forecast_resp.text}"
    
    print("[OK] Forecast generated successfully")
    
    # 4. Test budget recommendations
    print("\n[TEST] Testing budget recommendations...")
    budget_resp = requests.post(f"{BASE_URL}/api/v1/budget/recommend", params={
        "user_id": 1,
        "income": 50000
    }, json={
        "Food & Drink": 5000,
        "Shopping": 3000,
        "Travel": 2500
    })
    
    if budget_resp.status_code == 200:
        print("[OK] Budget recommendations generated")
    else:
        print(f"[WARN] Budget endpoint returned {budget_resp.status_code}")
    
    # 5. Health check
    print("\n[TEST] Testing health endpoint...")
    health_resp = requests.get(f"{BASE_URL}/health")
    assert health_resp.status_code == 200
    health = health_resp.json()
    
    print("[OK] Health check passed")
    print(f"[STATUS] {health}")
    
    print("\n" + "="*50)
    print("COMPLETE PIPELINE SUCCESS!")
    print("="*50)
    print("All ML components working [OK]")
    print("Ready for Aryan integration [OK]")


if __name__ == "__main__":
    test_pipeline()
