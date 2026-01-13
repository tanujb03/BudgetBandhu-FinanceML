"""Quick test script for the API pipeline"""
import sys
sys.path.insert(0, '.')

from intelligence.categorizer import TransactionCategorizer
from intelligence.anomaly_detector import AnomalyDetector

# Test data
transactions = [
    {"date": "2026-01-01", "amount": 150, "description": "Swiggy order #123"},
    {"date": "2026-01-02", "amount": 50000, "description": "Salary credited"}
]

print("1. Testing Categorizer...")
categorizer = TransactionCategorizer()
cat_result = categorizer.process({'transactions': transactions})
print(f"   Categorized: {cat_result['stats']}")

print("\n2. Testing Anomaly Detector...")
anomaly_detector = AnomalyDetector(
    model_path="models/isolation_forest/model.pkl",
    category_map_path="models/isolation_forest/category_map.json"  
)
anomaly_result = anomaly_detector.process({'transactions': cat_result['result']})
print(f"   Anomalies: {anomaly_result['stats']}")

print("\n3. Full Pipeline Result:")
for txn in anomaly_result['result']:
    print(f"   {txn['description'][:30]:30} | {txn['category']:15} | Anomaly: {txn['is_anomaly']}")

print("\nSUCCESS! Pipeline works.")
