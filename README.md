# Unisys Challenge 07 — Credit Card Fraud Detection with Quantum Machine Learning (QSVM)

This repository implements an end-to-end, leakage-free comparison between classical fraud detection baselines (**Logistic Regression**, **Random Forest**), a standalone **4-qubit Quantum Kernel Support Vector Machine (QSVM)**, and a **Two-Stage (Pre-Filter + QSVM)** cascade built with PennyLane (`lightning.qubit`) and `scikit-learn`.

---

## Project Structure

- `data_and_baselines.py` — Loads `data\creditcard.csv` if present (or generates a deterministic 25,000-row synthetic dataset with a `0.200%` fraud rate), applies a stratified 80/20 split, fits `RobustScaler` strictly on the training split, and evaluates Logistic Regression and Random Forest baselines.
- `qsvm_fraud.py` — Reuses the leak-free split and scaling pipeline, compresses 30 scaled features down to 4 dimensions via a train-only `StandardScaler -> PCA(4) -> StandardScaler -> tanh` angle pipeline, evaluates a 4-qubit ZZ-entangling compute-uncompute quantum kernel, trains `SVC(kernel="precomputed", class_weight="balanced", probability=True)`, adds a Stage-1 classical pre-filter (`LogisticRegression`) with train-OOF routing thresholds, and prints PennyLane circuit diagnostics and benchmark metrics.
- `report_and_deliverables.py` — Reuses `qsvm_fraud.py` to evaluate Logistic Regression, Random Forest, standalone QSVM, and Two-Stage (Pre-Filter + QSVM) on the exact same 500-sample stratified split (`350` train / `150` test by default) and exports `qsvm_circuit.png`, `pr_comparison.png`, and `results.csv`.

---

## How to Run (`.venv`)

All commands use the project virtual environment at `E:\unisys_codered\.venv\Scripts\python.exe`.

> **Dataset note:** Place the Kaggle credit card dataset at `E:\unisys_codered\data\creditcard.csv` to run on real transactions. When absent, the pipeline automatically falls back to a deterministic synthetic dataset (`25,000` samples, `30` features, `50` fraud cases / `0.200%`).

1. **Run classical baselines on the full 80/20 split:**
   ```powershell
   E:\unisys_codered\.venv\Scripts\python.exe E:\unisys_codered\data_and_baselines.py
   ```

2. **Run the QSVM smoke test (500 total samples: 350 train / 150 test + shape/kernel/routing assertions):**
   ```powershell
   E:\unisys_codered\.venv\Scripts\python.exe E:\unisys_codered\qsvm_fraud.py --smoke-test
   ```

3. **Run the full QSVM + Two-Stage pipeline (defaults to 500 total samples: 350 train / 150 test; customizable via flags):**
   ```powershell
   E:\unisys_codered\.venv\Scripts\python.exe E:\unisys_codered\qsvm_fraud.py
   ```

4. **Generate the unified benchmark table, circuit diagram, and PR comparison chart:**
   ```powershell
   E:\unisys_codered\.venv\Scripts\python.exe E:\unisys_codered\report_and_deliverables.py
   ```

---

## Quantum Circuit Diagnostics

The QSVM uses a 2-layer, 4-qubit ZZ-entangling feature map (`Hadamard` + `RY(x)` + `RZ(x)` followed by ring `CNOT–RZ(x_i * x_j)–CNOT` entanglers) inside a compute-uncompute fidelity kernel circuit $|\langle \phi(x_1) | \phi(x_2) \rangle|^2$, inspected via `qml.specs` (`qsvm_circuit.png`):

| Metric | Value |
| --- | --- |
| PennyLane device | `lightning.qubit` |
| Qubit count | `4` |
| Feature map layers | `2` |
| Total gate count (compute + uncompute) | `96` |
| Circuit depth | `60` |
| Gate breakdown | `Hadamard`: 8, `RY`: 8, `RZ`: 16, `CNOT`: 16, `Adjoint(CNOT)`: 16, `Adjoint(RZ)`: 16, `Adjoint(RY)`: 8, `Adjoint(Hadamard)`: 8 |

---

## Comparative Findings

### Unified Benchmark (`report_and_deliverables.py` / `results.csv`)
All four models were trained on the exact same `350`-sample training subset (`21` fraud, `6.00%`) and evaluated on the same `150`-sample test subset (`9` fraud, `6.00%`) drawn from `E:\unisys_codered\data\creditcard.csv` (`500` total samples, preserving the `6.00%` class ratio across splits). Classical models used all `30` `RobustScaler`-normalized features; QSVM compressed those features on the training subset to `4` PCA dimensions (`52.22%` explained variance) to match `4` qubits. In the Two-Stage pipeline, the Stage-1 classical pre-filter routed `80/150` test transactions (`53.33%`, probability band `[0.0033, 0.6500]`) to the QSVM.

| Model | TP | TN | FP | FN | Precision | Recall | F1 | ROC-AUC | PR-AUC | Runtime (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 8 | 136 | 5 | 1 | 0.6154 | 0.8889 | 0.7273 | 0.9764 | 0.9145 | 0.0163 |
| Random Forest | 8 | 139 | 2 | 1 | 0.8000 | 0.8889 | 0.8421 | 0.9448 | 0.8797 | 0.7137 |
| QSVM (4-qubit ZZ) | 5 | 140 | 1 | 4 | 0.8333 | 0.5556 | 0.6667 | 0.9212 | 0.6875 | 2.6790 |
| Two-Stage (Pre-Filter + QSVM) | 8 | 137 | 4 | 1 | 0.6667 | 0.8889 | 0.7619 | 0.9819 | 0.9201 | 2.5364 |

### Key Takeaways
- **Two-Stage cascade gains:** Routing only uncertain transactions (`80/150`, `53.33%` escalation rate) through the 4-qubit QSVM achieved the highest ranking metrics across all evaluated models (`ROC-AUC = 0.9819`, `PR-AUC = 0.9201`), while improving precision (`0.6667` vs. `0.6154`) and `F1` (`0.7619` vs. `0.7273`) over standalone Logistic Regression at the same `0.8889` recall (`8/9` fraud cases).
- **Precision vs. recall tradeoff:** Standalone QSVM achieved the highest precision (`0.8333`, only `1` false positive) on `4` PCA components, but missed `4/9` fraud cases (`Recall = 0.5556`), whereas Random Forest achieved the highest `F1` (`0.8421`, `Precision = 0.8000`, `Recall = 0.8889`).
- **Dimensionality compression bottleneck:** Compressing `30` features down to `4` PCA components retained `52.22%` of feature variance in the `350`-sample training subset, limiting standalone QSVM recall compared to the `30`-feature classical baselines.
- **Runtime vs. accuracy:** Using statevector caching (`kernel mode=statevector`), standalone QSVM took `2.6790s` (`1.9156s` in `--smoke-test`) and Two-Stage took `2.5364s` (`1.7029s` in `--smoke-test`) for `350` train / `150` test samples—slower than Logistic Regression (`0.0163s`) and Random Forest (`0.7137s`). Users can still pass `--train-samples 40 --test-samples 24 --kernel-mode qnode` for a smaller pairwise QNode check.

Deliverables generated by `report_and_deliverables.py`:
- `qsvm_circuit.png` — Visual diagram of the 4-qubit compute-uncompute quantum kernel circuit.
- `pr_comparison.png` — Precision-Recall curves with PR-AUC and `0.0600` prevalence baseline.
- `results.csv` — Machine-readable summary of all confusion counts, metrics, and runtimes.

---

## Scaling & Hardware Noise Limitations

1. **Quadratic kernel scaling ($O(N^2)$):** Computing a full training Gram matrix requires $N_{\text{train}}(N_{\text{train}} - 1)/2$ unique kernel evaluations and $N_{\text{test}} \times N_{\text{train}}$ test evaluations. On a `20,000`-transaction training set, direct pairwise evaluation would require ~`200 million` circuit evaluations—impractical on both simulators and QPUs without landmark/Nyström approximations.
2. **Qubit bottleneck & lossy compression:** Current NISQ-scale qubit budgets (`4` qubits here) force aggressive dimensionality reduction (`30 -> 4` via PCA), sacrificing nearly half of the dataset variance (`52.22%` retained) before quantum encoding even begins.
3. **Two-qubit gate noise and circuit depth:** Each compute-uncompute kernel call executes `96` gates at circuit depth `60`, including `32` total `CNOT`/`Adjoint(CNOT)` entangling gates. On real superconducting or trapped-ion hardware, two-qubit gate infidelities, readout errors, and decoherence rapidly degrade state overlap estimates.
4. **Finite-shot variance and kernel concentration:** On physical QPUs, kernel entries are estimated from $S$ measurement shots (shot noise $\propto 1/\sqrt{S}$). With deeper entangling circuits or more qubits, kernel values concentrate exponentially around a constant, flattening decision boundaries unless bandwidth/angle scaling is carefully tuned.
5. **Extreme class imbalance calibration:** At `~0.2%` real-world fraud prevalence, probability calibration (`Platt scaling` via `SVC(probability=True)`) and decision thresholds must be tuned on held-out validation splits rather than default `0.5` thresholds.

---

## 4-Phase Deployment Roadmap

1. **Phase 1 — Classical Baseline & Leak-Free Feature Governance**
   - Deploy `Logistic Regression` and `Random Forest` (or gradient-boosted trees) as production baselines behind the strict split/scaler contract (`RobustScaler` fitted on training windows only).
   - Establish cost-weighted fraud alerting thresholds and continuous PR-AUC / false-positive-rate SLAs.

2. **Phase 2 — Simulator-Grade QML Kernel R&D & Feature Selection**
   - Replace unsupervised PCA compression with supervised feature selection or trainable classical projection heads (e.g., metric-learning / autoencoder bottlenecks) that preserve fraud-relevant variance in `4–8` qubits.
   - Benchmark kernel-target alignment and bandwidth scaling across balanced subsamples before touching quantum hardware.

3. **Phase 3 — Scalable & Noise-Resilient Quantum Execution**
   - Introduce **Nyström / landmark kernel approximations** (reducing complexity from $O(N^2)$ to $O(N \cdot M)$ with $M \ll N$ support prototypes) and batch circuit execution.
   - Validate transpiled circuits under realistic noise models and apply error mitigation (zero-noise extrapolation, readout error mitigation) on `8–16` qubit QPUs.

4. **Phase 4 — Hybrid Shadow Scoring & Selective Routing**
   - Deploy QSVM in shadow mode alongside classical production models, routing only ambiguous/high-value transactions (where classical confidence sits near the decision boundary) to quantum-enhanced scoring.
   - Monitor concept drift, calibration stability, QPU queue latency, and end-to-end fraud capture lift before promoting to active decisioning.
