"""Quantum Kernel SVM (QSVM) and Two-Stage Pre-Filter Pipeline for Unisys Challenge 07.

Reuses the leak-free data loading and RobustScaler split pipeline from
``data_and_baselines.py``, compresses scaled features to 4 dimensions using a
train-only ``StandardScaler -> PCA(4) -> StandardScaler -> tanh`` pipeline,
evaluates a 4-qubit PennyLane ZZ-style feature map and compute-uncompute
quantum kernel, trains ``SVC(kernel="precomputed")``, and benchmarks:
  1. Standalone classical baselines (Logistic Regression, Random Forest)
  2. Standalone 4-qubit QSVM
  3. Two-Stage (Classical Pre-Filter + Selective 4-qubit QSVM) pipeline
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pennylane as qml
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data_and_baselines import (
    DEFAULT_DATA_PATH,
    RANDOM_STATE,
    EvaluationResult,
    evaluate_model,
    load_fraud_dataset,
    prepare_stratified_splits,
)

N_QUBITS = 4


@dataclass(frozen=True)
class CircuitDiagnostics:
    """Summary of quantum circuit resources reported by PennyLane specs."""

    device_name: str
    num_qubits: int
    gate_count: int
    circuit_depth: int
    gate_breakdown: dict[str, int]


@dataclass(frozen=True)
class BenchmarkEntry:
    """Evaluation metrics paired with wall-clock runtime and predicted scores."""

    metrics: EvaluationResult
    runtime_s: float
    y_prob: np.ndarray


@dataclass(frozen=True)
class PreFilterSummary:
    """Diagnostics for the Stage-1 classical pre-filter and routing band."""

    low_thresh: float
    high_thresh: float
    routed_count: int
    test_count: int
    escalation_rate: float


@dataclass(frozen=True)
class BenchmarkSuiteResult:
    """Complete outputs from running baselines, standalone QSVM, and Two-Stage QSVM."""

    source: str
    train_samples: int
    train_fraud: int
    test_samples: int
    test_fraud: int
    pca_explained_variance: float
    kernel_mode_standalone: str
    kernel_mode_two_stage: str
    diagnostics: CircuitDiagnostics
    prefilter: PreFilterSummary
    entries: list[BenchmarkEntry]
    y_test: np.ndarray
    kernel_qnode: object


def select_stratified_subset(
    X: np.ndarray,
    y: np.ndarray,
    n_samples: int | None,
    min_positives: int = 4,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Select a stratified subset while guaranteeing enough minority samples.

    When ``n_samples`` is too small for proportional sampling at ~0.2% fraud
    rate to yield ``min_positives`` fraud examples, a minimum positive floor is
    applied within that split so both classes remain well-represented.
    """
    total = len(y)
    if n_samples is None or n_samples >= total:
        return X, y

    rng = np.random.default_rng(random_state)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)

    if len(pos_idx) == 0 or len(neg_idx) == 0:
        raise ValueError("Both classes must be present in the split before subsetting.")

    target_pos = int(round(n_samples * (len(pos_idx) / total)))
    n_pos = min(len(pos_idx), max(min_positives, target_pos))
    n_pos = min(n_pos, n_samples - 1)
    n_neg = min(len(neg_idx), n_samples - n_pos)

    chosen_pos = rng.choice(pos_idx, size=n_pos, replace=False)
    chosen_neg = rng.choice(neg_idx, size=n_neg, replace=False)
    chosen = np.concatenate([chosen_pos, chosen_neg])
    rng.shuffle(chosen)
    return X[chosen], y[chosen]


def fit_quantum_feature_compressor(
    X_train: np.ndarray,
    X_test: np.ndarray,
    n_qubits: int = N_QUBITS,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray, Pipeline]:
    """Fit scaler + PCA(n_components=4) on X_train only and bound rotation angles."""
    compressor = Pipeline(
        steps=[
            ("pre_pca_scaler", StandardScaler()),
            ("pca", PCA(n_components=n_qubits, random_state=random_state)),
            ("angle_scaler", StandardScaler()),
        ]
    )
    Z_train = compressor.fit_transform(X_train)
    Z_test = compressor.transform(X_test)

    # Smoothly map standardized PCA components into (-pi/2, pi/2) to prevent phase wrapping.
    X_train_angles = (0.5 * np.pi) * np.tanh(0.5 * Z_train)
    X_test_angles = (0.5 * np.pi) * np.tanh(0.5 * Z_test)
    return X_train_angles, X_test_angles, compressor


def build_quantum_kernel_components(
    n_qubits: int = N_QUBITS,
    n_layers: int = 2,
    device_name: str = "lightning.qubit",
):
    """Create the 4-qubit feature map, compute-uncompute QNode, and state QNode."""
    dev = qml.device(device_name, wires=n_qubits)

    def feature_map(x: np.ndarray) -> None:
        """Apply a 4-qubit ZZ-entangling quantum feature map."""
        for _ in range(n_layers):
            for wire in range(n_qubits):
                qml.Hadamard(wires=wire)
                qml.RY(x[wire], wires=wire)
                qml.RZ(x[wire], wires=wire)
            for wire in range(n_qubits):
                next_wire = (wire + 1) % n_qubits
                phi = x[wire] * x[next_wire]
                qml.CNOT(wires=[wire, next_wire])
                qml.RZ(phi, wires=next_wire)
                qml.CNOT(wires=[wire, next_wire])

    @qml.qnode(dev)
    def kernel_qnode(x1: np.ndarray, x2: np.ndarray):
        feature_map(x1)
        qml.adjoint(feature_map)(x2)
        return qml.probs(wires=range(n_qubits))

    @qml.qnode(dev)
    def state_qnode(x: np.ndarray):
        feature_map(x)
        return qml.state()

    def quantum_kernel(x1: np.ndarray, x2: np.ndarray) -> float:
        """Evaluate fidelity kernel |<phi(x1)|phi(x2)>|^2 via compute-uncompute."""
        probs = kernel_qnode(x1, x2)
        return float(np.clip(np.real(probs[0]), 0.0, 1.0))

    return feature_map, kernel_qnode, state_qnode, quantum_kernel


def inspect_circuit_diagnostics(
    kernel_qnode,
    n_qubits: int = N_QUBITS,
    device_name: str = "lightning.qubit",
) -> CircuitDiagnostics:
    """Extract qubit count, total gate count, and depth using PennyLane specs."""
    sample = np.zeros(n_qubits, dtype=float)
    specs = qml.specs(kernel_qnode)(sample, sample)
    resources = specs.resources
    gate_breakdown = {str(k): int(v) for k, v in resources.gate_counts.items()}
    return CircuitDiagnostics(
        device_name=device_name,
        num_qubits=int(specs.num_device_wires),
        gate_count=int(resources.num_gates),
        circuit_depth=int(resources.depth),
        gate_breakdown=gate_breakdown,
    )


def compute_kernel_matrix_qnode(
    X_a: np.ndarray,
    X_b: np.ndarray,
    quantum_kernel,
    symmetric: bool = False,
) -> np.ndarray:
    """Compute a quantum kernel matrix by evaluating the pairwise QNode."""
    n_a, n_b = len(X_a), len(X_b)
    K = np.empty((n_a, n_b), dtype=float)

    if symmetric:
        if n_a != n_b:
            raise ValueError("Symmetric Gram matrix requires X_a and X_b of equal length.")
        for i in range(n_a):
            K[i, i] = 1.0
            for j in range(i + 1, n_b):
                val = quantum_kernel(X_a[i], X_b[j])
                K[i, j] = val
                K[j, i] = val
        return K

    for i in range(n_a):
        for j in range(n_b):
            K[i, j] = quantum_kernel(X_a[i], X_b[j])
    return K


def compute_kernel_matrices(
    X_train_q: np.ndarray,
    X_test_q: np.ndarray,
    quantum_kernel,
    state_qnode,
    mode: str = "auto",
) -> tuple[np.ndarray, np.ndarray, str]:
    """Compute training Gram matrix and test-vs-train quantum kernel matrix."""
    n_train = len(X_train_q)
    n_test = len(X_test_q)
    pairwise_evals = (n_train * (n_train - 1)) // 2 + n_test * n_train

    selected_mode = mode
    if mode == "auto":
        selected_mode = "qnode" if pairwise_evals <= 3000 else "statevector"

    if selected_mode == "qnode":
        K_train = compute_kernel_matrix_qnode(
            X_train_q, X_train_q, quantum_kernel, symmetric=True
        )
        if n_test == 0:
            K_test = np.empty((0, n_train), dtype=float)
        else:
            K_test = compute_kernel_matrix_qnode(
                X_test_q, X_train_q, quantum_kernel, symmetric=False
            )
    elif selected_mode == "statevector":
        train_states = np.vstack([state_qnode(x) for x in X_train_q])
        K_train = np.abs(train_states @ train_states.conj().T) ** 2
        K_train = 0.5 * (K_train + K_train.T)
        np.fill_diagonal(K_train, 1.0)
        if n_test == 0:
            K_test = np.empty((0, n_train), dtype=float)
        else:
            test_states = np.vstack([state_qnode(x) for x in X_test_q])
            K_test = np.abs(test_states @ train_states.conj().T) ** 2
    else:
        raise ValueError(f"Unsupported kernel mode: {mode}")

    K_train = np.clip(K_train, 0.0, 1.0)
    K_test = np.clip(K_test, 0.0, 1.0)
    return K_train, K_test, selected_mode


def fit_classical_prefilter_and_band(
    X_train: np.ndarray,
    y_train: np.ndarray,
    low_thresh: float | None = None,
    high_thresh: float | None = None,
    random_state: int = RANDOM_STATE,
) -> tuple[LogisticRegression, float, float]:
    """Fit a fast classical pre-filter and choose an uncertain routing band.

    Thresholds are chosen from out-of-fold probabilities on ``X_train`` only,
    preventing any leakage of test labels or test score distributions.
    """
    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))
    n_splits = max(2, min(5, n_pos, n_neg))

    base_clf = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=random_state,
    )

    if low_thresh is None or high_thresh is None:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        oof_probs = cross_val_predict(
            base_clf, X_train, y_train, cv=cv, method="predict_proba"
        )[:, 1]
        if low_thresh is None:
            low_thresh = min(0.45, float(np.quantile(oof_probs, 0.50)))
        if high_thresh is None:
            high_thresh = max(0.65, float(np.quantile(oof_probs, 0.90)))

    if low_thresh >= high_thresh:
        raise ValueError(
            f"Expected low_thresh < high_thresh, got [{low_thresh:.4f}, {high_thresh:.4f}]."
        )

    fitted_prefilter = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=random_state,
    )
    fitted_prefilter.fit(X_train, y_train)
    return fitted_prefilter, float(low_thresh), float(high_thresh)


def build_results_dataframe(entries: list[BenchmarkEntry]) -> pd.DataFrame:
    """Convert benchmark entries into a DataFrame for printing and CSV export."""
    rows = [
        {
            "Model": e.metrics.model,
            "TP": e.metrics.tp,
            "TN": e.metrics.tn,
            "FP": e.metrics.fp,
            "FN": e.metrics.fn,
            "Precision": round(e.metrics.precision, 4),
            "Recall": round(e.metrics.recall, 4),
            "F1": round(e.metrics.f1, 4),
            "ROC-AUC": round(e.metrics.roc_auc, 4),
            "PR-AUC": round(e.metrics.pr_auc, 4),
            "Runtime_s": round(e.runtime_s, 4),
        }
        for e in entries
    ]
    return pd.DataFrame(rows)


def format_benchmark_table(df: pd.DataFrame) -> str:
    """Format a benchmark results DataFrame into an aligned ASCII table."""
    headers = list(df.columns)
    str_rows = [
        [
            str(row["Model"]),
            f"{int(row['TP'])}",
            f"{int(row['TN'])}",
            f"{int(row['FP'])}",
            f"{int(row['FN'])}",
            f"{row['Precision']:.4f}",
            f"{row['Recall']:.4f}",
            f"{row['F1']:.4f}",
            f"{row['ROC-AUC']:.4f}",
            f"{row['PR-AUC']:.4f}",
            f"{row['Runtime_s']:.4f}",
        ]
        for _, row in df.iterrows()
    ]

    widths = [
        max(len(headers[col]), *(len(r[col]) for r in str_rows))
        for col in range(len(headers))
    ]

    def _fmt(values: list[str]) -> str:
        return " | ".join(
            val.ljust(widths[i]) if i == 0 else val.rjust(widths[i])
            for i, val in enumerate(values)
        )

    sep = "-+-".join("-" * w for w in widths)
    return "\n".join([_fmt(headers), sep, *(_fmt(r) for r in str_rows)])


def verify_smoke_test_outputs(
    X_train_q: np.ndarray,
    X_test_q: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    K_train: np.ndarray,
    K_test: np.ndarray,
    K_test_routed: np.ndarray,
    routed_mask: np.ndarray,
    quantum_kernel,
    state_qnode,
    suite: BenchmarkSuiteResult,
) -> None:
    """Assert tensor shapes, kernel validity, routing consistency, and metrics."""
    n_train, n_test = len(y_train), len(y_test)
    assert X_train_q.shape == (n_train, N_QUBITS), f"Unexpected X_train_q shape: {X_train_q.shape}"
    assert X_test_q.shape == (n_test, N_QUBITS), f"Unexpected X_test_q shape: {X_test_q.shape}"
    assert K_train.shape == (n_train, n_train), f"Unexpected K_train shape: {K_train.shape}"
    assert K_test.shape == (n_test, n_train), f"Unexpected K_test shape: {K_test.shape}"
    assert K_test_routed.shape == (int(np.sum(routed_mask)), n_train), (
        f"Unexpected K_test_routed shape: {K_test_routed.shape}"
    )

    for name, mat in [("K_train", K_train), ("K_test", K_test), ("K_test_routed", K_test_routed)]:
        assert np.all(np.isfinite(mat)), f"{name} contains non-finite values"
        assert np.all((mat >= -1e-9) & (mat <= 1.0 + 1e-9)), f"{name} out of [0, 1] bounds"

    assert np.allclose(K_train, K_train.T, atol=1e-7), "K_train is not symmetric"
    assert np.allclose(np.diag(K_train), 1.0, atol=1e-7), "K_train diagonal is not 1.0"

    if n_train >= 2 and n_test >= 1:
        qnode_val = quantum_kernel(X_test_q[0], X_train_q[0])
        psi_a = state_qnode(X_test_q[0])
        psi_b = state_qnode(X_train_q[0])
        sv_val = float(np.abs(np.vdot(psi_a, psi_b)) ** 2)
        assert abs(qnode_val - sv_val) < 1e-6, (
            f"QNode ({qnode_val:.8f}) and statevector ({sv_val:.8f}) kernels disagree"
        )

    assert 0.0 <= suite.prefilter.escalation_rate <= 1.0
    assert suite.prefilter.low_thresh < suite.prefilter.high_thresh

    for entry in suite.entries:
        m = entry.metrics
        assert m.tp + m.tn + m.fp + m.fn == n_test
        assert 0.0 <= m.roc_auc <= 1.0
        assert 0.0 <= m.pr_auc <= 1.0
        assert np.all(np.isfinite(entry.y_prob))
        assert np.all((entry.y_prob >= -1e-9) & (entry.y_prob <= 1.0 + 1e-9))


def run_benchmark_suite(
    data_path: Path = DEFAULT_DATA_PATH,
    smoke_test: bool = False,
    train_samples: int | None = None,
    test_samples: int | None = None,
    n_layers: int = 2,
    kernel_mode: str = "auto",
    device_name: str = "lightning.qubit",
    low_thresh: float | None = None,
    high_thresh: float | None = None,
    random_state: int = RANDOM_STATE,
) -> BenchmarkSuiteResult:
    """Evaluate classical baselines, standalone QSVM, and Two-Stage QSVM on shared splits."""
    train_samples = train_samples or 350
    test_samples = test_samples or 150
    min_train_pos = max(4, int(round(0.06 * train_samples)))
    min_test_pos = max(2, int(round(0.06 * test_samples)))

    X, y, source = load_fraud_dataset(data_path=data_path, random_state=random_state)
    X_train_scaled, X_test_scaled, y_train_full, y_test_full, _ = prepare_stratified_splits(
        X, y, test_size=0.2, random_state=random_state
    )

    X_train_sub, y_train_sub = select_stratified_subset(
        X_train_scaled,
        y_train_full,
        n_samples=train_samples,
        min_positives=min_train_pos,
        random_state=random_state,
    )
    X_test_sub, y_test_sub = select_stratified_subset(
        X_test_scaled,
        y_test_full,
        n_samples=test_samples,
        min_positives=min_test_pos,
        random_state=random_state + 1,
    )

    entries: list[BenchmarkEntry] = []

    classical_models = [
        (
            "Logistic Regression",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=random_state,
            ),
        ),
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=6,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
    ]

    for name, clf in classical_models:
        t0 = time.perf_counter()
        clf.fit(X_train_sub, y_train_sub)
        y_pred = clf.predict(X_test_sub)
        y_prob = clf.predict_proba(X_test_sub)[:, 1]
        elapsed = time.perf_counter() - t0
        entries.append(
            BenchmarkEntry(
                metrics=evaluate_model(name, y_test_sub, y_pred, y_prob),
                runtime_s=elapsed,
                y_prob=y_prob,
            )
        )

    _, kernel_qnode, state_qnode, quantum_kernel = build_quantum_kernel_components(
        n_qubits=N_QUBITS, n_layers=n_layers, device_name=device_name
    )
    diagnostics = inspect_circuit_diagnostics(
        kernel_qnode, n_qubits=N_QUBITS, device_name=device_name
    )

    # Standalone 4-qubit QSVM (evaluates all test transactions through QSVM)
    q_start = time.perf_counter()
    X_train_q, X_test_q, compressor = fit_quantum_feature_compressor(
        X_train_sub, X_test_sub, n_qubits=N_QUBITS, random_state=random_state
    )
    pca_var = float(np.sum(compressor.named_steps["pca"].explained_variance_ratio_))
    K_train, K_test, used_mode_standalone = compute_kernel_matrices(
        X_train_q, X_test_q, quantum_kernel, state_qnode, mode=kernel_mode
    )
    qsvm = SVC(
        kernel="precomputed",
        class_weight="balanced",
        probability=True,
        random_state=random_state,
    )
    qsvm.fit(K_train, y_train_sub)
    y_pred_q = qsvm.predict(K_test)
    y_prob_q = qsvm.predict_proba(K_test)[:, 1]
    q_elapsed = time.perf_counter() - q_start
    entries.append(
        BenchmarkEntry(
            metrics=evaluate_model("QSVM (4-qubit ZZ)", y_test_sub, y_pred_q, y_prob_q),
            runtime_s=q_elapsed,
            y_prob=y_prob_q,
        )
    )

    # Two-Stage pipeline: Stage-1 classical pre-filter -> selective Stage-2 QSVM
    two_stage_start = time.perf_counter()
    prefilter, resolved_low, resolved_high = fit_classical_prefilter_and_band(
        X_train_sub,
        y_train_sub,
        low_thresh=low_thresh,
        high_thresh=high_thresh,
        random_state=random_state,
    )
    p_test_pre = prefilter.predict_proba(X_test_sub)[:, 1]
    routed_mask = (p_test_pre >= resolved_low) & (p_test_pre <= resolved_high)

    X_train_q2, X_test_q2, _ = fit_quantum_feature_compressor(
        X_train_sub, X_test_sub, n_qubits=N_QUBITS, random_state=random_state
    )
    K_train_2, K_test_routed, used_mode_two_stage = compute_kernel_matrices(
        X_train_q2,
        X_test_q2[routed_mask],
        quantum_kernel,
        state_qnode,
        mode=kernel_mode,
    )
    qsvm_stage2 = SVC(
        kernel="precomputed",
        class_weight="balanced",
        probability=True,
        random_state=random_state,
    )
    qsvm_stage2.fit(K_train_2, y_train_sub)

    p_two_stage = p_test_pre.copy()
    if np.any(routed_mask):
        p_qsvm_routed = qsvm_stage2.predict_proba(K_test_routed)[:, 1]
        p_two_stage[routed_mask] = 0.5 * p_test_pre[routed_mask] + 0.5 * p_qsvm_routed
    y_pred_two_stage = (p_two_stage >= 0.5).astype(int)
    two_stage_elapsed = time.perf_counter() - two_stage_start

    entries.append(
        BenchmarkEntry(
            metrics=evaluate_model(
                "Two-Stage (Pre-Filter + QSVM)",
                y_test_sub,
                y_pred_two_stage,
                p_two_stage,
            ),
            runtime_s=two_stage_elapsed,
            y_prob=p_two_stage,
        )
    )

    prefilter_summary = PreFilterSummary(
        low_thresh=resolved_low,
        high_thresh=resolved_high,
        routed_count=int(np.sum(routed_mask)),
        test_count=len(y_test_sub),
        escalation_rate=float(np.mean(routed_mask)),
    )

    suite = BenchmarkSuiteResult(
        source=source,
        train_samples=len(y_train_sub),
        train_fraud=int(y_train_sub.sum()),
        test_samples=len(y_test_sub),
        test_fraud=int(y_test_sub.sum()),
        pca_explained_variance=pca_var,
        kernel_mode_standalone=used_mode_standalone,
        kernel_mode_two_stage=used_mode_two_stage,
        diagnostics=diagnostics,
        prefilter=prefilter_summary,
        entries=entries,
        y_test=y_test_sub,
        kernel_qnode=kernel_qnode,
    )

    if smoke_test:
        verify_smoke_test_outputs(
            X_train_q=X_train_q,
            X_test_q=X_test_q,
            y_train=y_train_sub,
            y_test=y_test_sub,
            K_train=K_train,
            K_test=K_test,
            K_test_routed=K_test_routed,
            routed_mask=routed_mask,
            quantum_kernel=quantum_kernel,
            state_qnode=state_qnode,
            suite=suite,
        )

    return suite


def print_benchmark_summary(suite: BenchmarkSuiteResult, header: str) -> pd.DataFrame:
    """Print dataset details, pre-filter routing stats, circuit specs, and table."""
    df = build_results_dataframe(suite.entries)
    pf = suite.prefilter
    diag = suite.diagnostics

    print(f"=== {header} ===")
    print(f"Dataset source      : {suite.source}")
    print(
        f"Train subset        : {suite.train_samples} samples "
        f"({suite.train_fraud} fraud, {100.0 * suite.train_fraud / suite.train_samples:.2f}%)"
    )
    print(
        f"Test subset         : {suite.test_samples} samples "
        f"({suite.test_fraud} fraud, {100.0 * suite.test_fraud / suite.test_samples:.2f}%)"
    )
    print(
        f"QSVM PCA-4 var      : {100.0 * suite.pca_explained_variance:.2f}% | "
        f"kernel modes: standalone={suite.kernel_mode_standalone}, "
        f"two-stage={suite.kernel_mode_two_stage}"
    )
    print(
        f"Pre-filter routing  : band=[{pf.low_thresh:.4f}, {pf.high_thresh:.4f}] | "
        f"escalated={pf.routed_count}/{pf.test_count} "
        f"({100.0 * pf.escalation_rate:.2f}%)"
    )
    print(
        f"Circuit diagnostics : device={diag.device_name}, "
        f"qubits={diag.num_qubits}, "
        f"gate_count={diag.gate_count}, "
        f"circuit_depth={diag.circuit_depth}"
    )
    print(f"Gate breakdown      : {diag.gate_breakdown}")
    print()
    print(format_benchmark_table(df))
    return df


def run_qsvm(
    data_path: Path = DEFAULT_DATA_PATH,
    smoke_test: bool = False,
    train_samples: int | None = None,
    test_samples: int | None = None,
    n_layers: int = 2,
    kernel_mode: str = "auto",
    device_name: str = "lightning.qubit",
    low_thresh: float | None = None,
    high_thresh: float | None = None,
    random_state: int = RANDOM_STATE,
) -> BenchmarkSuiteResult:
    """Run the full QSVM + Pre-Filter suite and print summary diagnostics."""
    suite = run_benchmark_suite(
        data_path=data_path,
        smoke_test=smoke_test,
        train_samples=train_samples,
        test_samples=test_samples,
        n_layers=n_layers,
        kernel_mode=kernel_mode,
        device_name=device_name,
        low_thresh=low_thresh,
        high_thresh=high_thresh,
        random_state=random_state,
    )
    mode_label = "SMOKE TEST" if smoke_test else "FULL BENCHMARK"
    print_benchmark_summary(
        suite,
        header=f"Unisys Challenge 07 — QSVM + Classical Pre-Filter ({mode_label})",
    )
    if smoke_test:
        print("\nSmoke checks        : PASSED (shapes, kernel bounds/symmetry, routing, metrics)")
    return suite


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="4-qubit PennyLane QSVM and Two-Stage Pre-Filter for Unisys Challenge 07."
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast stratified smoke test verifying shapes, kernels, routing, and metrics.",
    )
    parser.add_argument(
        "--train-samples",
        type=int,
        default=None,
        help="Number of training samples to use (default: 350).",
    )
    parser.add_argument(
        "--test-samples",
        type=int,
        default=None,
        help="Number of test samples to use (default: 150).",
    )
    parser.add_argument(
        "--n-layers",
        type=int,
        default=2,
        help="Number of ZZ feature map repetitions (default: 2).",
    )
    parser.add_argument(
        "--kernel-mode",
        choices=["auto", "qnode", "statevector"],
        default="auto",
        help="Kernel evaluation backend (default: auto).",
    )
    parser.add_argument(
        "--device",
        default="lightning.qubit",
        help="PennyLane device name (default: lightning.qubit).",
    )
    parser.add_argument(
        "--low-thresh",
        type=float,
        default=None,
        help="Optional lower pre-filter probability bound (default: derived from train OOF).",
    )
    parser.add_argument(
        "--high-thresh",
        type=float,
        default=None,
        help="Optional upper pre-filter probability bound (default: derived from train OOF).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_qsvm(
        smoke_test=args.smoke_test,
        train_samples=args.train_samples,
        test_samples=args.test_samples,
        n_layers=args.n_layers,
        kernel_mode=args.kernel_mode,
        device_name=args.device,
        low_thresh=args.low_thresh,
        high_thresh=args.high_thresh,
    )


if __name__ == "__main__":
    main()
