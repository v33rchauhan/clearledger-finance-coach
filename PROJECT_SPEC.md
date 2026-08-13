# ClearLedger Personal Finance Coach — Project Specification

## 1) Introduction to Personal Finance Coach & Spending Analyzer

### 1.1 Project Overview
**ClearLedger Personal Finance Coach** is a modular Python application that transforms raw financial transaction data into actionable personal-finance guidance.

It combines:
- Data cleaning and integration
- Financial analytics
- Monthly spending prediction
- Rule-based personalized recommendations
- Dashboard visualization and chatbot interaction

### 1.2 Vision
Enable users to answer three core questions quickly:
1. **What happened?** (analytics)
2. **What is likely to happen next?** (prediction)
3. **What should I do now?** (recommendations + coach)

### 1.3 Primary Users
- Individual users who want spending visibility and budgeting support
- Students/evaluators reviewing an end-to-end applied data science system

---

## 2) Problem Statement

Personal finance data is often difficult to interpret due to fragmented records and low explainability. Users usually lack:
- A consolidated view of spending, income, and budget limits
- Forecasts that anticipate near-term overspending risk
- Personalized, practical actions tied to measurable impact
- An intuitive interface (dashboard + chatbot) for guidance

**ClearLedger** addresses this by creating a complete pipeline from raw data to financial decisions.

---

## 3) Architecture Overview

### 3.1 Architectural Style
The system follows a **modular monolith** pattern, with explicit functional layers and shared data contracts.

| Layer | Purpose | Key Module(s) |
|---|---|---|
| Data Ingestion | Load and validate raw files | `load_data.py` |
| Preprocessing | Clean and merge source datasets | `preprocess.py` |
| Analytics | Compute KPI-level summaries | `analytics.py` |
| Prediction | Forecast next-month spend | `predictor.py` |
| Recommendations | Generate personalized actions | `recommendations.py` |
| Conversational | Intent-based financial Q&A | `coach.py` |
| Presentation | Interactive UI and chat | `dashboard.py` |
| Orchestration | End-to-end CLI workflow demo | `main.py` |

### 3.2 Data Flow
1. Source files are loaded and schema-validated.
2. Transactions are normalized and merged with user/card/MCC metadata.
3. Monthly analytics features and summaries are computed.
4. Forecast model predicts customer next-month spending.
5. Recommendation rules combine patterns + limits + forecast.
6. Dashboard and chatbot surface results to the user.

---

## 4) Folder Structure

```text
clearledger-finance-coach/
├── data/
│   ├── users.csv
│   ├── cards.csv
│   ├── transactions.csv
│   └── mcc_codes.json
├── load_data.py
├── preprocess.py
├── analytics.py
├── predictor.py
├── recommendations.py
├── coach.py
├── dashboard.py
├── main.py
├── requirements.txt
├── README.md
└── PROJECT_SPEC.md
```

### 4.1 Structure Rationale
- Keeps each concern isolated and testable
- Supports assignment readability and evaluation
- Enables future extension with minimal coupling

---

## 5) Dataset Specification

### 5.1 Source Datasets

| File | Type | Description | Key Fields |
|---|---|---|---|
| `users.csv` | CSV | User profile and financial context | `id`, `yearly_income`, `total_debt`, `credit_score`, `monthly_discretionary_limits` |
| `cards.csv` | CSV | Card account metadata | `id`, `client_id`, `credit_limit`, `card_type`, `has_chip` |
| `transactions.csv` | CSV | Transaction ledger | `id`, `date`, `client_id`, `card_id`, `amount`, `mcc` |
| `mcc_codes.json` | JSON | Merchant category mapping | `mcc` -> `mcc_description` |

### 5.2 Data Preparation Rules
- Parse currency-like strings to numeric
- Parse dates to datetime
- Normalize boolean-like fields (YES/NO)
- Validate required columns before processing
- Preserve key columns (`client_id`, `card_id`, `mcc`) for joins

### 5.3 Merging Logic
- `transactions.client_id` -> `users.id`
- `transactions.card_id` -> `cards.id`
- `transactions.mcc` -> `mcc_codes.mcc`

Output: a single cleaned DataFrame used by analytics, prediction, recommendations, and coach.

---

## 6) Module Specification

### 6.1 Module Summary Table

| Module | Core Responsibility | Main Outputs |
|---|---|---|
| `load_data.py` | Ingestion, schema checks, normalization | Clean source DataFrames |
| `preprocess.py` | Amount/date cleanup, dataset merge | Unified cleaned DataFrame |
| `analytics.py` | Monthly and category metrics | KPI DataFrames |
| `predictor.py` | Feature engineering + model training/inference | Spending forecast + MAE/RMSE |
| `recommendations.py` | Rule-based financial advice generation | Ranked recommendation list |
| `coach.py` | Intent detection and conversational response generation | Structured text answers |
| `dashboard.py` | Streamlit UI integration | Interactive analytics + chat |
| `main.py` | Full pipeline demonstration | CLI workflow outputs |

### 6.2 Key Functional Contracts
- `get_cleaned_dataframe(...)` in `preprocess.py` is the canonical downstream input.
- `train_spending_predictor(...)` returns reusable prediction artifacts.
- `generate_personalized_recommendations(...)` depends on cleaned data + forecast context.
- `FinanceCoach.answer_question(...)` routes user intent to analytics/prediction/recommendation-aware responses.

---

## 7) Environment & Configuration

This section defines the minimum runtime setup required to execute the project reliably.

### 7.1 Required Python Version
- **Recommended:** Python `3.11.x`
- **Supported (expected):** Python `3.10+`

> Note: The project uses modern typing and current versions of `pandas`, `scikit-learn`, and `streamlit`; Python 3.10+ is recommended for compatibility.

### 7.2 Operating Environment
- Local development machine (Windows/macOS/Linux)
- Terminal access for CLI execution
- Local filesystem access to project directory and `data/` files
- Internet access only needed during dependency installation

### 7.3 Virtual Environment Setup
Create an isolated Python environment before installing dependencies.

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS/Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 7.4 Dependency Installation
Install project dependencies from `requirements.txt`:

```bash
pip install -r requirements.txt
```

If needed, verify installation:

```bash
python -c "import pandas, numpy, sklearn, streamlit; print('Dependencies OK')"
```

### 7.5 Project Folder Structure (Runtime-Critical)
The following files/folders are required for successful execution:

```text
clearledger-finance-coach/
|-- data/
|   |-- users.csv
|   |-- cards.csv
|   |-- transactions.csv
|   `-- mcc_codes.json
|-- load_data.py
|-- preprocess.py
|-- analytics.py
|-- predictor.py
|-- recommendations.py
|-- coach.py
|-- dashboard.py
|-- main.py
`-- requirements.txt
```

### 7.6 Dataset Locations and Assumptions
- Default dataset directory: `./data/`
- Expected files:
  - `data/users.csv`
  - `data/cards.csv`
  - `data/transactions.csv`
  - `data/mcc_codes.json`
- File names and column schema must match expected loader definitions.
- If dataset paths change, `DatasetPaths` in `load_data.py` must be updated accordingly.

### 7.7 Execution Commands

#### 7.7.1 End-to-End CLI Workflow
Run full pipeline demonstration:

```bash
python main.py
```

Optional CLI flags:

```bash
python main.py --transaction-limit 50000
python main.py --customer-id 140
python main.py --interactive-chat
```

#### 7.7.2 Streamlit Dashboard
Launch the web dashboard:

```bash
streamlit run dashboard.py
```

### 7.8 Runtime Configuration Controls
Current configurable runtime controls include:
- `transaction_limit` (controls dataset sample size for faster development runs)
- `customer_id` selection (CLI flag and dashboard sidebar)
- `interactive_chat` mode in `main.py`

### 7.9 Configuration Assumptions for Successful Execution
- The current working directory is the project root.
- The `data/` folder exists and contains all required files.
- CSV/JSON data is readable and not corrupted.
- `transactions.csv` may be large; sufficient memory should be available for full-load runs.
- For limited-resource environments, use `--transaction-limit` for faster/smaller runs.

### 7.10 Troubleshooting Notes
- If `ModuleNotFoundError` occurs, confirm virtual environment activation and reinstall dependencies.
- If dashboard startup is slow, model training and full data load may be the cause; retry with smaller local tests via CLI limits.
- If schema validation errors appear, verify dataset headers match expected names in `load_data.py`.


## 8) Implementation Methodology

### 8.1 Development Sequence
1. Define architecture and module boundaries.
2. Build ingestion and preprocessing foundations.
3. Add analytics layer and verify metric correctness.
4. Implement prediction pipeline and evaluate with time-based split.
5. Implement recommendation rules using forecast + user constraints.
6. Build coach and dashboard integration.
7. Add end-to-end workflow script and project documentation.

### 8.2 Validation Approach
- Syntax checks for all modules
- Module-level smoke tests
- End-to-end runs (`main.py`)
- Dashboard interaction checks for selected customers

---

## 9) Workflow (End-to-End)

| Step | Input | Process | Output |
|---|---|---|---|
| 1. Load | Raw CSV/JSON | Parse, normalize, validate | Source DataFrames |
| 2. Preprocess | Source DataFrames | Clean + merge | Unified cleaned dataset |
| 3. Analyze | Cleaned dataset | Aggregate metrics | KPI DataFrames |
| 4. Predict | Cleaned dataset | Feature engineering + model inference | Next-month spend forecast |
| 5. Recommend | Metrics + prediction | Rule evaluation and prioritization | Recommendation list |
| 6. Coach/UI | All outputs | Q&A + visualization | User-facing insights |

---

## 10) Assumptions

1. Input datasets follow expected schema and field semantics.
2. Monthly income can be approximated as `yearly_income / 12`.
3. At least minimal history exists for meaningful lag-based forecasting.
4. Recommendation rules are advisory and not regulated financial advice.
5. Global model error metrics are acceptable as coarse confidence context.

---

## 11) Known Constraints & Limitations

### 11.1 Data and Modeling
- Forecasting currently targets **next-month spending** only.
- Sparse customer histories can reduce predictive reliability.
- Recommendation rules are deterministic heuristics, not causal optimization.

### 11.2 Conversational Layer
- Intent detection is keyword-based and may miss nuanced phrasing.
- Multi-turn memory/context management is limited.

### 11.3 Product/Engineering
- No production authentication or multi-tenant security boundaries in prototype scope.
- No model registry/versioning persistence in current implementation.
- Limited automated test coverage compared with production standards.

---

## 12) Evaluation Checklist (University Acceptance Criteria)

Use this checklist as formal acceptance criteria before submission.  
A criterion is considered **Pass** only when evidence (output screenshot, console log, or file artifact) is available.

### 12.1 Data Loading
- [ ] All source files (`users.csv`, `cards.csv`, `transactions.csv`, `mcc_codes.json`) load successfully.
- [ ] Required-column validation triggers clear errors for malformed input files.
- [ ] Loaded DataFrames contain expected dtypes for numeric, text, and date-like fields.
- [ ] Data-loading utilities run without runtime exceptions on the provided dataset.

### 12.2 Data Preprocessing
- [ ] Transaction `amount` values are converted to numeric format and invalid rows handled safely.
- [ ] Transaction `date` values are converted to datetime format and invalid dates handled safely.
- [ ] Transactions are correctly merged with user, card, and MCC metadata.
- [ ] Preprocessing output returns a non-empty, analytics-ready DataFrame with expected merged columns.

### 12.3 Analytics Generation
- [ ] Monthly spending is computed correctly per customer/month.
- [ ] Monthly income and discretionary-limit aggregations avoid transaction-level double counting.
- [ ] Merchant category spending analysis returns sorted category totals.
- [ ] Customer transaction summary metrics (count, total, average, first/last date) are generated correctly.

### 12.4 Spending Prediction
- [ ] Monthly customer feature table is generated with required lag and profile features.
- [ ] Model training completes successfully using a time-based train/test split.
- [ ] Forecast function returns next-month spending for valid customers.
- [ ] Model quality metrics (MAE and RMSE) are reported and interpretable.
- [ ] Insufficient-history edge cases are handled with clear user-facing errors/fallback behavior.

### 12.5 Recommendation Generation
- [ ] Recommendation engine generates personalized outputs for a valid customer.
- [ ] Rules correctly incorporate spending pattern, discretionary limit, category concentration, and forecast.
- [ ] Recommendations include priority, rationale, and expected financial impact.
- [ ] Recommendation ordering is deterministic (priority first, impact second).

### 12.6 Streamlit Dashboard
- [ ] Dashboard launches successfully via `streamlit run dashboard.py`.
- [ ] Customer selector updates all KPI cards, charts, and recommendation panels.
- [ ] Visualizations render correctly for spending trends, category spending, budget utilization, and predicted spending.
- [ ] Dashboard handles empty/low-data states gracefully without crashing.

### 12.7 AI Finance Coach Chatbot
- [ ] Chat interface accepts user questions and returns responses in-app.
- [ ] Responses are generated through integrated analytics/prediction/recommendation logic.
- [ ] Supported question intents (summary, budget, categories, prediction, recommendations, cashflow) return relevant outputs.
- [ ] Invalid customer or unsupported data scenarios return clear, non-breaking feedback.

### 12.8 End-to-End Workflow Execution
- [ ] `main.py` executes the full pipeline from loading to chatbot demonstration.
- [ ] CLI options (`--transaction-limit`, `--customer-id`, `--interactive-chat`) function as documented.
- [ ] End-to-end run produces coherent outputs across analytics, prediction, and recommendations for the same customer context.
- [ ] No critical runtime exceptions occur during a full demonstration run.

### 12.9 Submission Evidence (Recommended)
- [ ] Console output capture of successful `python main.py` run.
- [ ] Screenshot(s) of dashboard KPI + charts + recommendations + chatbot response.
- [ ] Included `README.md`, `PROJECT_SPEC.md`, and `requirements.txt` align with implemented functionality.


## 13) Future Scope

### 13.1 Modeling
- Confidence intervals / probabilistic forecasts
- Alternative models (e.g., LightGBM/XGBoost)
- Persisted model lifecycle and experiment tracking

### 13.2 Recommendation Intelligence
- Configurable thresholds and confidence scoring
- Richer what-if simulation and goal optimization

### 13.3 Coach & UX
- Improved NLP intent classification
- Better conversational memory and follow-up handling
- Additional dashboard filters and exportable reports

### 13.4 Engineering Quality
- Expanded unit/integration/regression tests
- CI/CD quality gates
- Structured logging, monitoring, and observability

---

## 14) Conclusion

The current ClearLedger implementation is a complete, modular assignment-scale personal finance system that covers the full lifecycle from raw financial data ingestion to interactive dashboard + chatbot decision support. The design is intentionally simple, maintainable, and extensible, making it suitable for submission while leaving clear paths for future enhancement.
