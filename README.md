# Unisys Challenge 07 — Hybrid Quantum-Classical Credit Card Fraud Detection (QSVM)

Production-ready, leak-free hybrid fraud detection system combining classical baselines (**Logistic Regression**, **Random Forest**), a **4-qubit PennyLane Quantum Kernel Support Vector Machine (QSVM)**, and a guardrailed **Two-Stage (Calibrated Classical Pre-Filter + Selective QSVM)** cascade with cost-sensitive threshold tuning, dispute-auditable reason codes, PSI drift monitoring, and a FastAPI scoring microservice.

---

## System Architecture

```mermaid
flowchart LR
    Tx["Incoming Transaction (30 Features)"] --> Scaler["Train-Only RobustScaler"]
    Scaler --> Stage1["Stage 1: Platt-Calibrated Logistic Regression"]
    Stage1 -- "p < 0.20 or p > 0.80 (Fast Path ~96%)" --> Thresh["Cost-Tuned Threshold (t* = 0.1510)"]
    Stage1 -- "0.20 <= p <= 0.80 (Gray-Zone ~4%)" --> Guard["Timeout & Exception Guard (timeout_s = 2.0s)"]
    Guard --> Red["Train-Only 4D Reducer (PCA-4 or Mutual-Info-4)"]
    Red --> QKernel["4-Qubit ZZ Quantum Kernel (Cached Train Statevectors / Shot QNode)"]
    QKernel --> Blend["Blended Score + QSVM Margin"]
    Guard -- "Timeout / Error Fallback" --> Thresh
    Blend --> Thresh
    Thresh --> Out["Decision + Stage-1 Top-3 & QSVM Margin Reason Codes"]
    Out -. "shadow_mode=True (Async Queue)" .-> Audit["shadow_audit.jsonl"]
```

### Repository Modules

- `data_and_baselines.py` — Loads `data\creditcard.csv` (or falls back to a deterministic 25,000-row synthetic dataset at `0.200%` fraud prevalence), performs a stratified 80/20 split, fits `RobustScaler` strictly on `X_train`, and benchmarks Logistic Regression and Random Forest.
- `qsvm_fraud.py` — Implements:
  - **`QuantumBackendConfig`**: Portable PennyLane device abstraction supporting analytic statevector execution (`backend="lightning.qubit", shots=None`) and shot-sampled QPU emulation (`backend="default.qubit", shots=1024`).
  - **Configurable Leak-Free 4-Feature Reduction**: `reduction="pca"` (`PCA(4)`) vs. `reduction="mutual_info"` (`SelectKBest(mutual_info_classif, k=4)`) fitted strictly on training folds before `StandardScaler -> tanh` angle bounding.
  - **`Stage2QuantumSVM`**: Caches fitted training embeddings (`N_train x 4`) and statevectors (`N_train x 16`) during `fit()` so inference on new test batches computes only `N_test x N_train` overlaps without recomputing `N_train x N_train` kernels, degrading gracefully to shot-sampled QNode overlaps when `shots` is set.
  - **Dispute Reason-Code Builders**: Ranks each transaction's top 3 contributing scaled features from Stage 1 (`|coef_i * x_scaled_i|`, direction, and scaled value) and extracts the signed Stage-2 RKHS hyperplane margin (`qsvm_decision_margin`).
- `field_guardrails.py` — Implements `tune_threshold_for_cost(y_true, y_prob, fn_cost=10.0, fp_cost=1.0)` on 5-fold stratified out-of-fold training probabilities and `score_with_fallback(...)` with `[0.20, 0.80]` gray-zone escalation, a strict `2.0s` timeout guard, automatic Stage-1 fallback, `p95_latency_ms` telemetry, and per-transaction dispute `reason_codes`.
- `report_and_deliverables.py` — Runs the unified 500-sample (`350` train / `150` test) benchmark, compares `PCA-4` vs. `Mutual-Info-4` and default (`0.50`) vs. cost-tuned (`0.1510`) Two-Stage performance, and exports `qsvm_circuit.png`, `pr_comparison.png`, `results.csv`, and `field_guardrails.log`.
- `drift_monitor.py` — Computes Population Stability Index (PSI) on the top 4 features between training reference data and incoming batches, checks whether Stage-2 escalation shifts by more than `±15%` from baseline, and emits structured JSON alerts.
- `serve_api.py` — FastAPI service (`GET /health`, `POST /score`) loading persisted Two-Stage artifacts (`artifacts\two_stage_artifacts.joblib`), scoring single or batch transactions via `score_with_fallback`, returning `{prediction, fraud_prob, stage_used, fallback_used, latency_ms, reason_codes}`, and logging `shadow_mode=True` traffic non-blockingly to `shadow_audit.jsonl`.
- `tests/test_pipeline.py` — Automated `pytest` suite verifying deterministic reproducibility, backend portability (`shots=None` vs. `shots=1024`), timeout fallback, zero data leakage, and FastAPI `POST /score` + shadow audit logging.

---

## How to Run (`.venv`)

All commands use the workspace virtual environment `E:\unisys_codered\.venv\Scripts\python.exe`.

### 1. Classical Baselines & QSVM Benchmark (`qsvm_fraud.py`)
```powershell
# Full 80/20 classical baselines
E:\unisys_codered\.venv\Scripts\python.exe E:\unisys_codered\data_and_baselines.py

# Default analytic QSVM + Two-Stage smoke test (lightning.qubit, shots=None, PCA-4 vs. Mutual-Info-4)
E:\unisys_codered\.venv\Scripts\python.exe E:\unisys_codered\qsvm_fraud.py --smoke-test

# Mutual-Information 4-feature reduction mode
E:\unisys_codered\.venv\Scripts\python.exe E:\unisys_codered\qsvm_fraud.py --reduction mutual_info

# Shot-based QPU simulation on default.qubit (graceful QNode fallback with 1024 shots)
E:\unisys_codered\.venv\Scripts\python.exe E:\unisys_codered\qsvm_fraud.py --backend default.qubit --shots 1024 --train-samples 40 --test-samples 20
```

### 2. Unified Deliverables & Field Guardrails (`report_and_deliverables.py`)
```powershell
E:\unisys_codered\.venv\Scripts\python.exe E:\unisys_codered\report_and_deliverables.py
```

### 3. Drift Monitor (`drift_monitor.py`)
```powershell
# Fast synthetic clean + drifted alert verification
E:\unisys_codered\.venv\Scripts\python.exe E:\unisys_codered\drift_monitor.py --smoke-test

# Evaluate top-4 feature PSI and ±15% Stage-2 escalation drift on the 350/150 split
E:\unisys_codered\.venv\Scripts\python.exe E:\unisys_codered\drift_monitor.py
```

### 4. FastAPI Scoring Server (`serve_api.py`)
```powershell
# In-process endpoint & shadow_audit.jsonl smoke test
E:\unisys_codered\.venv\Scripts\python.exe E:\unisys_codered\serve_api.py --smoke-test

# Start live FastAPI server on http://127.0.0.1:8000 (Swagger UI at /docs)
E:\unisys_codered\.venv\Scripts\python.exe E:\unisys_codered\serve_api.py --host 127.0.0.1 --port 8000

# Score a transaction from PowerShell (with shadow_mode=true logging to shadow_audit.jsonl)
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/score" -ContentType "application/json" -Body '{"features": {"Time": 406.0, "V10": -2.7723, "V12": -2.8999, "V14": -4.2893, "V17": -2.8301, "Amount": 149.62}, "shadow_mode": true}'
```

### 5. Automated Test Suite (`pytest`)
```powershell
E:\unisys_codered\.venv\Scripts\python.exe -m pytest -v
```

---

## Benchmark & Guardrail Highlights (`350` Train / `150` Test)

| Model | Threshold | TP | TN | FP | FN | Precision | Recall | F1 | ROC-AUC | PR-AUC | Expected Cost (`10·FN + FP`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | `0.5000` | 8 | 136 | 5 | 1 | 0.6154 | 0.8889 | 0.7273 | 0.9764 | 0.9145 | `15.0` |
| Random Forest | `0.5000` | 8 | 139 | 2 | 1 | 0.8000 | 0.8889 | 0.8421 | 0.9448 | 0.8797 | `12.0` |
| QSVM (4-qubit ZZ, PCA-4) | `0.5000` | 5 | 140 | 1 | 4 | 0.8333 | 0.5556 | 0.6667 | 0.9212 | 0.6875 | `41.0` |
| Two-Stage (Pre-Filter + QSVM, PCA-4) | `0.5000` | 8 | 137 | 4 | 1 | 0.6667 | 0.8889 | 0.7619 | 0.9819 | 0.9201 | `14.0` |
| Two-Stage (Pre-Filter + QSVM, Mutual-Info-4) | `0.5000` | 8 | 137 | 4 | 1 | 0.6667 | 0.8889 | 0.7619 | 0.9732 | 0.9121 | `14.0` |
| Two-Stage Guardrailed (Default `0.50`) | `0.5000` | 5 | 141 | 0 | 4 | 1.0000 | 0.5556 | 0.7143 | 0.9764 | 0.9145 | `40.0` |
| **Two-Stage Guardrailed (Cost-Tuned)** | **`0.1510`** | **8** | **141** | **0** | **1** | **1.0000** | **0.8889** | **0.9412** | **0.9764** | **0.9145** | **`10.0`** |

- **Quantum Circuit Specs**: `4` qubits, `2` ZZ-entangling layers, `96` total compute-uncompute gates, circuit depth `60`.
- **Guardrail Telemetry**: `escalation_rate = 4.00%` (`6/150` routed in `[0.20, 0.80]`), `fallback_count = 0`, `p95_latency_ms = ~6.0 ms`.
