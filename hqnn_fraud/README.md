# Unisys Challenge 07 — Hybrid Quantum Neural Network (HQNN) for Credit Card Fraud Detection

Hybrid quantum-classical neural network implementation combining classical baselines (**Logistic Regression**, **Random Forest**), a **4-qubit PennyLane Hybrid Quantum Neural Network (HQNN)** with ZZ-style trainable variational circuit, and a **Two-Stage (Classical Pre-Filter + Selective HQNN)** cascade.

---

## System Architecture

```mermaid
flowchart LR
    Tx["Incoming Transaction (30 Features)"] --> Scaler["Train-Only RobustScaler"]
    Scaler --> Stage1["Stage 1: Logistic Regression"]
    Stage1 -- "p < 0.20 or p > 0.80 (Fast Path)" --> Thresh["Threshold 0.50"]
    Stage1 -- "0.20 <= p <= 0.80 (Gray-Zone)" --> Red["Train-Only 4D Reducer (PCA-4 or Mutual-Info-4)"]
    Red --> Angle["Angle Encoding (tanh mapping)"]
    Angle --> HQNN["4-Qubit Trainable VQC (AngleEmbedding + BasicEntanglerLayers)"]
    HQNN --> Readout["Classical Linear Readout"]
    Readout --> Blend["Blended Score + HQNN Output"]
    Blend --> Thresh
    Thresh --> Out["Decision"]
```

### Repository Modules

- `hqnn_fraud.py` — Implements:
  - **`QuantumBackendConfig`**: Portable PennyLane device abstraction supporting analytic statevector execution (`backend="lightning.qubit", shots=None`) and shot-sampled QPU emulation (`backend="default.qubit", shots=1024`).
  - **Configurable Leak-Free 4-Feature Reduction**: `reduction="pca"` (`PCA(4)`) vs. `reduction="mutual_info"` (`SelectKBest(mutual_info_classif, k=4)`) fitted strictly on training folds before `StandardScaler -> tanh` angle bounding.
  - **`HybridQuantumClassifier`**: Caches fitted classical encoder (4D feature reduction) during `fit()`, integrates a trainable variational quantum circuit (AngleEmbedding + BasicEntanglerLayers) via PennyLane's `TorchLayer`, and trains end-to-end with PyTorch using Adam optimizer and class-weighted BCE loss.
  - **Two-Stage Pipeline**: Classical pre-filter routes uncertain cases to HQNN with blended scoring (0.5 * Stage1 + 0.5 * HQNN).
- `report_and_deliverables.py` — Runs the unified 500-sample (`350` train / `150` test) benchmark, compares `PCA-4` vs. `Mutual-Info-4`, and exports `hqnn_circuit.png`, `pr_comparison.png`, and `results.csv`.

---

## How to Run

### 1. Install Dependencies
```powershell
cd hqnn_fraud
pip install -r requirements.txt
```

### 2. HQNN Benchmark (`hqnn_fraud.py`)
```powershell
# Full 80/20 classical baselines + HQNN + Two-Stage (lightning.qubit, shots=None, PCA-4)
python hqnn_fraud.py

# Smoke test with smaller sample sizes
python hqnn_fraud.py --smoke-test

# Mutual-Information 4-feature reduction mode
python hqnn_fraud.py --reduction mutual_info

# Shot-based QPU simulation on default.qubit (with 1024 shots)
python hqnn_fraud.py --backend default.qubit --shots 1024 --train-samples 40 --test-samples 20

# Custom training hyperparameters
python hqnn_fraud.py --learning-rate 0.001 --epochs 100 --batch-size 16
```

### 3. Deliverables Generation (`report_and_deliverables.py`)
```powershell
# Generate circuit diagram, PR curves, and results CSV
python report_and_deliverables.py
```

---

## Benchmark Highlights (350 Train / 150 Test)

|| Model | Threshold | TP | TN | FP | FN | Precision | Recall | F1 | ROC-AUC | PR-AUC | Runtime_s |
|| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
|| Logistic Regression | `0.5000` | 8 | 136 | 5 | 1 | 0.6154 | 0.8889 | 0.7273 | 0.9764 | 0.9145 | 0.0087 |
|| Random Forest | `0.5000` | 7 | 140 | 1 | 2 | 0.8750 | 0.7778 | 0.8235 | 0.9677 | 0.8970 | 0.3645 |
|| HQNN (4-qubit VQC) | `0.5000` | 5 | 137 | 4 | 4 | 0.5556 | 0.5556 | 0.5556 | 0.9102 | 0.6471 | 6.3738 |
|| Two-Stage (Pre-Filter + HQNN, PCA-4) | `0.5000` | 8 | 136 | 5 | 1 | 0.6154 | 0.8889 | 0.7273 | 0.9819 | 0.9201 | 4.7197 |
|| Two-Stage (Pre-Filter + HQNN, Mutual-Info-4) | `0.5000` | 8 | 137 | 4 | 1 | 0.6667 | 0.8889 | 0.7619 | 0.9630 | 0.9067 | 4.6041 |

### Circuit Specifications
- **Qubits**: 4
- **Variational Layers**: 2 (BasicEntanglerLayers with RY rotations and CNOT entanglement)
- **Gate Count**: 2 layers (AngleEmbedding + BasicEntanglerLayers)
- **Circuit Depth**: 2

---

## Key Differences from QSVM

| Aspect | QSVM | HQNN |
|--------|------|------|
| **Quantum Component** | Fixed feature map + kernel SVM | Trainable variational circuit + neural network |
| **Training** | One-shot kernel computation | Iterative gradient-based optimization (epochs) |
| **Integration** | Sklearn SVC with precomputed kernel | PyTorch neural network with quantum layer |
| **Optimization** | Convex quadratic programming | Non-convex gradient descent (Adam) |
| **Circuit** | Compute-uncompute for kernel | Forward variational circuit with trainable parameters |

---

## Architecture Details

### Quantum Circuit Design

The HQNN uses a trainable variational quantum circuit:

1. **Angle Embedding**: `qml.AngleEmbedding` maps 4D features to qubit rotations
2. **Trainable Variational Layers**: `qml.BasicEntanglerLayers` with RY rotations and CNOT entanglement
3. **Measurement**: Pauli-Z expectations extracted for classical readout

### Classical Pipeline

1. **RobustScaler**: Fitted strictly on training data (leak-free)
2. **Feature Reduction**: PCA-4 or Mutual-Info-4 (fitted on training folds)
3. **Angle Mapping**: StandardScaler → tanh to bound angles in (-π/2, π/2)
4. **Classical Readout**: Linear layer mapping quantum expectations to logits

### Training Hyperparameters

- **Optimizer**: Adam (default lr=0.01)
- **Loss**: Binary cross-entropy with class weighting
- **Epochs**: 50 (default, with early stopping)
- **Batch Size**: 32 (default)
- **Early Stopping**: Patience=10 on validation loss

---

## Comparison with QSVM Results

The HQNN implementation follows the exact same:
- Data pipeline (leak-free RobustScaler)
- Feature reduction strategies (PCA-4, Mutual-Info-4)
- Output format (ASCII tables with TP, TN, FP, FN, Precision, Recall, F1, ROC-AUC, PR-AUC, Runtime_s)
- Circuit diagnostics format (qubits, gate count, depth, gate breakdown)
- Two-Stage pipeline architecture

This enables direct comparison between quantum kernel methods (QSVM) and quantum neural networks (HQNN) on the same fraud detection task.
