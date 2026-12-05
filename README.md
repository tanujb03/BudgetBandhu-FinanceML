# BudgetBandhu FinanceML

A standalone finance-intelligence backend for BudgetBandhu. This repository contains a FastAPI service and modular Python components for transaction categorization, anomaly detection, savings forecasting, budget recommendations and financial insights.

It is the original ML-focused codebase that later contributed to the broader BudgetBandhu V2 project. V2 is maintained separately: [BudgetBandhu V2](https://github.com/tanujb03/BudgetBandhu--v2).

<p align="center">
  <strong>Transaction intelligence · Anomaly detection · Savings forecasting · Budget recommendations</strong>
</p>

---

## Capabilities

### 1. Transaction categorization
The `TransactionCategorizer` applies Indian-context, description-based rules to map transactions into 15 categories:

- Food & Drink
- Rent
- Utilities
- Shopping
- Entertainment
- Travel
- Health & Fitness
- Investment
- Salary
- EMI
- Insurance
- Education
- Groceries
- Personal Care
- Other

The categorizer returns the selected category, a method label and a confidence-like score. The current implementation uses the rule-based path. Although a Phi-3.5 Mini Instruct LoRA adapter is included in `models/phi3_categorizer/`, the adapter-loading and fallback inference methods in `intelligence/categorizer.py` are placeholders; the model is **not currently invoked by this categorizer**.

### 2. Transaction anomaly detection
The `AnomalyDetector` loads a trained scikit-learn Isolation Forest artifact and a category-encoding map.

Current feature vector:
- Transaction amount
- Encoded transaction category

The detector returns:
- `is_anomaly`
- `anomaly_score`
- Severity label (`high`, `medium` or `low`)

### 3. Savings forecasting
The `LSTMSavingsForecaster` loads a two-layer LSTM model with 64 hidden units and produces recursive predictions for:
- 7 days
- 30 days
- 90 days

The model uses a 30-step, single-feature input sequence. If fewer than 30 values are provided, the implementation left-pads the sequence with zeros.

**Important:** the returned confidence intervals are currently a placeholder calculated as ±10% of each prediction. They are not statistically calibrated uncertainty bounds. The code also expects the saved weights to match the architecture defined in `intelligence/forecaster.py`.

### 4. Budget recommendations
The `PolicyLearner` uses historical category spending, income and per-category multipliers to suggest allocations. User feedback updates the multipliers within a bounded range.

Despite the legacy `q_learning` artifact directory and method names, the current implementation describes itself as simplified, memory-weighted policy learning—not a full reinforcement-learning agent.

### 5. Financial insights
The insights endpoint calculates:
- Category-level transaction summaries
- Top spending categories
- Recent-versus-previous transaction-window trends
- Anomaly summaries
- A heuristic financial-health score
- Text-based spending observations

The health score is a simple formula in the current implementation and should be treated as an illustrative indicator, not a validated financial assessment.

---

## Architecture

```mermaid
flowchart TD
    C[Client / BudgetBandhu frontend] --> API[FastAPI application]
    API --> CAT[Transaction categorizer]
    API --> AN[Isolation Forest detector]
    API --> LSTM[LSTM savings forecaster]
    API --> POLICY[Budget policy learner]
    API --> INS[Financial insights]
    CAT --> OUT[Processed transaction data]
    AN --> OUT
    OUT --> INS
    MODELS[Saved model artifacts] --> AN
    MODELS --> LSTM
    MODELS --> POLICY
    ADAPTER[Phi-3.5 LoRA adapter] -. present, not wired into categorizer .-> CAT
```

### Project structure

```text
BudgetBandhu-FinanceML/
├── api/
│   ├── main.py
│   ├── middleware/
│   └── routes/
│       └── insights.py
├── intelligence/
│   ├── base.py
│   ├── categorizer.py
│   ├── anomaly_detector.py
│   ├── forecaster.py
│   └── policy_learner.py
├── models/
│   ├── isolation_forest/
│   ├── lstm_forecaster/
│   ├── phi3_categorizer/
│   └── q_learning/
├── scripts/
├── tests/
├── test_payload.json
└── test_pipeline.py
```

---

## Technology stack

| Area | Technologies |
|---|---|
| API | FastAPI, Uvicorn, Pydantic |
| Data processing | Pandas, NumPy |
| Machine learning | scikit-learn, Isolation Forest |
| Deep learning | PyTorch, LSTM |
| NLP model artifacts | Microsoft Phi-3.5 Mini Instruct, PEFT / LoRA |
| Model utilities | joblib, JSON |

---

## API reference

The application exposes the following routes from `api/main.py`:

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | API and component availability |
| `POST` | `/api/v1/transactions/upload` | Categorize and anomaly-score a batch of transaction records |
| `POST` | `/api/v1/transactions/upload-csv` | Process transactions from an uploaded CSV |
| `POST` | `/api/v1/insights` | Return insights, anomalies and category breakdown |
| `POST` | `/api/v1/forecast` | Generate savings forecasts |
| `POST` | `/api/v1/budget/recommend` | Generate category-level budget recommendations |

Interactive API documentation is available at `/docs` when the service is running.

### Example: batch transaction processing

```http
POST /api/v1/transactions/upload
Content-Type: application/json
```

```json
{
  "user_id": 101,
  "transactions": [
    {
      "date": "2026-01-01",
      "amount": 450,
      "description": "Swiggy order"
    },
    {
      "date": "2026-01-02",
      "amount": 1200,
      "description": "Uber ride"
    },
    {
      "date": "2026-01-03",
      "amount": 2500,
      "description": "Amazon purchase"
    }
  ]
}
```

The response includes processed transactions, categorization statistics, anomaly statistics and a timestamp.

### Example: forecast request

```http
POST /api/v1/forecast
Content-Type: application/json
```

```json
{
  "user_id": 101,
  "historical_spending": [
    1200, 950, 1400, 800, 1100, 1250, 900
  ],
  "horizon": "30d"
}
```

Supported horizon values in the model implementation are `7d`, `30d` and `90d`.

---

## Local setup

### Prerequisites
- Python 3.10 or later recommended
- pip
- Git
- The model artifacts present in the repository

### 1. Clone the repository

```bash
git clone https://github.com/tanujb03/BudgetBandhu-FinanceML.git
cd BudgetBandhu-FinanceML
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

There is currently no root `requirements.txt` committed in this repository. Install the packages imported by the API and model components:

```bash
pip install fastapi "uvicorn[standard]" python-multipart pydantic pandas numpy scikit-learn joblib torch transformers peft
```

Depending on your environment, install the PyTorch build appropriate for your CPU/GPU from the [official PyTorch installation selector](https://pytorch.org/get-started/locally/).

### 4. Start the API

Run from the repository root so the relative model paths resolve:

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

- API root: [http://localhost:8000](http://localhost:8000)
- Swagger UI: [http://localhost:8000/docs](http://localhost:8000/docs)
- Health check: [http://localhost:8000/health](http://localhost:8000/health)

The application loads the Isolation Forest, LSTM and policy artifacts during startup. If an expected artifact is missing or incompatible, startup may fail.

---

## Tests and scripts

The repository includes:
- `test_pipeline.py`
- `scripts/test_all_endpoints.py`
- `scripts/test_complete_pipeline.py`
- `tests/test_intelligence.py`

Run the relevant test or script from the repository root after installing its dependencies. The checked-in test files should be reviewed for their current completeness before treating them as a comprehensive automated test suite.

---

## Implementation caveats

A few details matter when using or evaluating this repository:

1. **In-memory processing:** transaction upload results are processed and returned by the API; the current implementation does not persist them to a database.
2. **Phi-3.5 integration:** the LoRA adapter artifacts are present, but the categorizer's model loader and inference fallback are placeholders.
3. **Forecast intervals:** the ±10% bounds are placeholders, not calibrated confidence intervals.
4. **Heuristic health score:** the financial-health score is a simple formula and is not a certified financial metric.
5. **Policy learning:** the current implementation adjusts category multipliers using feedback counters; it is not a full Q-learning training loop.
6. **Agent integration:** `api/main.py` attempts to import optional agent, memory and RAG modules. If those modules are unavailable, the core API is configured to continue without the chat router.

These caveats are documented to make the repository easier to understand and reproduce without overstating what is currently wired up.

---

## Project lineage

This repository contains the original standalone FinanceML implementation. The integrated product evolved into [BudgetBandhu V2](https://github.com/tanujb03/BudgetBandhu--v2), which brings together the frontend, finance intelligence and additional personal-finance workflows.

