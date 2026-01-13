"""
FastAPI Main Application
ML Orchestration + Agent Integration.

Author: Tanuj
Date: Jan 13, 2026
"""
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import io
from typing import List, Dict, Optional

# Core imports
from intelligence.categorizer import TransactionCategorizer
from intelligence.anomaly_detector import AnomalyDetector
from intelligence.forecaster import LSTMSavingsForecaster
from intelligence.policy_learner import PolicyLearner

# Route imports
from api.routes.insights import router as insights_router

# Agent integration (Aryan)
try:
    from core.agent_controller import AgentController
    from core.memory_system import MemorySystem
    from intelligence.phi3_rag import Phi3RAG
    from api.routes.chat import router as chat_router, set_agent_controller
    AGENT_AVAILABLE = True
except ImportError as e:
    print(f"[WARNING] Agent not available: {e}")
    AGENT_AVAILABLE = False

app = FastAPI(title="Quant.ai - BudgetBandhu ML API v2.0", version="2.0")

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ===== INITIALIZE ML COMPONENTS =====
print("[API] Initializing ML components...")

# Categorizer
categorizer = TransactionCategorizer(phi3_model_path="models/phi3_categorizer")

# Anomaly detector
anomaly_detector = AnomalyDetector(
    model_path="models/isolation_forest/model.pkl",
    category_map_path="models/isolation_forest/category_map.json"
)

# Forecaster
forecaster = LSTMSavingsForecaster(model_path="models/lstm_forecaster/model.pth")

# Policy Learner
policy_learner = PolicyLearner(q_table_path="models/q_learning/q_table.npy")

# Agent controller (if Aryan finished)
if AGENT_AVAILABLE:
    memory_system = MemorySystem()
    phi3_rag = Phi3RAG(model_path="models/phi3_chatbot")
    
    agent_controller = AgentController(
        memory_system=memory_system,
        phi3_rag=phi3_rag
    )
    
    # Set agent in chat routes
    set_agent_controller(agent_controller)
    
    app.include_router(chat_router)
    print("[API] Agent controller integrated [OK]")

# Include insights router
app.include_router(insights_router)

print("[API] ML components initialized [OK]")


# ===== API MODELS =====
class TransactionUploadRequest(BaseModel):
    user_id: int
    transactions: Optional[List[Dict]] = None


class ForecastRequest(BaseModel):
    user_id: int
    historical_spending: List[float]
    horizon: str = "30d"


# ===== HELPER FUNCTIONS =====
def _generate_insights(transactions: List[Dict]) -> List[Dict]:
    """Generate simple insights from categorized transactions"""
    insights = []
    
    # Calculate category totals
    category_totals = {}
    for txn in transactions:
        cat = txn.get('category', 'Other')
        amount = txn.get('amount', 0)
        category_totals[cat] = category_totals.get(cat, 0) + amount
    
    # Find top spending category
    if category_totals:
        top_cat = max(category_totals, key=category_totals.get)
        insights.append({
            'type': 'top_spending',
            'message': f"Your highest spending is in {top_cat}: ₹{category_totals[top_cat]:.2f}",
            'category': top_cat,
            'amount': category_totals[top_cat]
        })
    
    return insights


def _category_breakdown(transactions: List[Dict]) -> Dict:
    """Calculate category-wise breakdown"""
    breakdown = {}
    total = 0
    
    for txn in transactions:
        cat = txn.get('category', 'Other')
        amount = txn.get('amount', 0)
        breakdown[cat] = breakdown.get(cat, 0) + amount
        total += amount
    
    # Add percentages
    result = {}
    for cat, amount in breakdown.items():
        result[cat] = {
            'amount': amount,
            'percentage': (amount / total * 100) if total > 0 else 0
        }
    
    return result


# ===== TRANSACTIONS ROUTE =====
@app.post("/api/v1/transactions/upload")
async def upload_transactions(request: TransactionUploadRequest):
    """
    Upload and process transactions.
    CSV upload → categorize → anomaly detection → store.
    """
    try:
        transactions = request.transactions or []
        
        if not transactions:
            raise HTTPException(status_code=400, detail="No transactions provided")
        
        # Step 1: Categorize
        print(f"[API] Categorizing {len(transactions)} transactions...")
        categorized = categorizer.process({'transactions': transactions})
        
        # Step 2: Anomaly detection
        print("[API] Running anomaly detection...")
        flagged = anomaly_detector.process({
            'transactions': categorized['result']
        })
        
        result = {
            'transactions': flagged['result'],
            'categorization_stats': categorized['stats'],
            'anomaly_stats': flagged['stats'],
            'timestamp': pd.Timestamp.now().isoformat()
        }
        
        print(f"[API] Processed {len(result['transactions'])} transactions")
        return result
        
    except Exception as e:
        print(f"[ERROR] Transactions endpoint: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# ===== CSV UPLOAD ROUTE =====
@app.post("/api/v1/transactions/upload-csv")
async def upload_transactions_csv(user_id: int, file: UploadFile = File(...)):
    """
    Upload transactions via CSV file.
    """
    try:
        content = await file.read()
        df = pd.read_csv(io.BytesIO(content))
        transactions = df.to_dict('records')
        
        if not transactions:
            raise HTTPException(status_code=400, detail="CSV file is empty")
        
        # Step 1: Categorize
        print(f"[API] Categorizing {len(transactions)} transactions from CSV...")
        categorized = categorizer.process({'transactions': transactions})
        
        # Step 2: Anomaly detection
        print("[API] Running anomaly detection...")
        flagged = anomaly_detector.process({
            'transactions': categorized['result']
        })
        
        result = {
            'user_id': user_id,
            'transactions': flagged['result'],
            'categorization_stats': categorized['stats'],
            'anomaly_stats': flagged['stats'],
            'timestamp': pd.Timestamp.now().isoformat()
        }
        
        return result
        
    except Exception as e:
        print(f"[ERROR] CSV upload endpoint: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# ===== INSIGHTS ROUTE =====
@app.post("/api/v1/insights")
async def get_insights(user_id: int, transactions: List[Dict]):
    """
    Generate financial insights.
    """
    try:
        # Categorization (if not already categorized)
        categorized = categorizer.process({'transactions': transactions})
        
        # Anomaly detection
        anomalies = anomaly_detector.process({
            'transactions': categorized['result']
        })
        
        # Simple insights
        insights = _generate_insights(categorized['result'])
        
        return {
            'insights': insights,
            'anomalies': [t for t in anomalies['result'] if t['is_anomaly']],
            'category_breakdown': _category_breakdown(categorized['result'])
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ===== FORECAST ROUTE =====
@app.post("/api/v1/forecast")
async def forecast_savings(request: ForecastRequest):
    """
    Forecast savings trajectory.
    """
    try:
        result = forecaster.process({
            'historical_spending': request.historical_spending,
            'horizon': request.horizon,
            'current_balance': 50000  # From session context
        })
        
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ===== BUDGET RECOMMENDATIONS ROUTE =====
@app.post("/api/v1/budget/recommend")
async def budget_recommendations(user_id: int, spending: Dict, income: float):
    """
    Budget recommendations via policy learning.
    """
    try:
        result = policy_learner.process({
            'historical_spending': spending,
            'income': income
        })
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ===== HEALTH CHECK =====
@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "version": "2.0",
        "agent_available": AGENT_AVAILABLE,
        "ml_components": {
            "categorizer": "ready",
            "anomaly_detector": "ready",
            "forecaster": "ready"
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
