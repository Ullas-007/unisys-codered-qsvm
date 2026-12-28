"""Quantum Kernel SVM (QSVM) and Two-Stage Pre-Filter Pipeline for Unisys Challenge 07.

Reuses the leak-free data loading and RobustScaler split pipeline from
``data_and_baselines.py``, compresses scaled features to 4 dimensions using a
train-only 4-feature reduction pipeline (``reduction="pca"`` via ``PCA(4)`` or
``reduction="mutual_info"`` via ``SelectKBest(mutual_info_classif, k=4)`` fitted
strictly on training folds) followed by ``StandardScaler -> tanh`` angle mapping,
evaluates a 4-qubit PennyLane ZZ-style feature map and quantum kernel, caches
fitted Stage-2 training embeddings and statevectors after ``fit()`` so inference
on new test batches computes only ``N_test x N_train`` overlaps, and benchmarks:
  1. Standalone classical baselines (Logistic Regression, Random Forest)
  2. Standalone 4-qubit QSVM
  3. Two-Stage (Classical Pre-Filter + Selective 4-qubit QSVM) pipeline, with a
     side-by-side comparison between PCA-4 and Mutual-Info-4.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
import time
from typing import Callable
import warnings

import numpy as np
import pandas as pd
import pennylane as qml
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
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
VALID_REDUCTION_MODES = ("pca", "mutual_info")
DEFAULT_CREDITCARD_FEATURE_NAMES = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]


@dataclass(frozen=True)
class QuantumBackendConfig:
    """Portable PennyLane device configuration for analytic or shot-based execution.

    Supports ``backend="lightning.qubit"`` (``shots=None``, analytic statevector
    simulation) and ``backend="default.qubit"`` with configurable ``shots``
    (e.g., ``shots=1024``) to emulate finite-shot QPU execution.
    """

    backend: str = "lightning.qubit"
    n_qubits: int = N_QUBITS
    n_layers: int = 2
    shots: int | None = None
    seed: int | None = RANDOM_STATE

    def __post_init__(self) -> None:
        if self.n_qubits < 1:
            raise ValueError(f"n_qubits must be >= 1; got {self.n_qubits}.")
        if self.n_layers < 1:
            raise ValueError(f"n_layers must be >= 1; got {self.n_layers}.")
        if self.shots is not None and int(self.shots) <= 0:
            raise ValueError(f"shots must be None or a positive integer; got {self.shots}.")

    @property
    def is_analytic(self) -> bool:
        """Return True when exact statevectors are available (shots is None)."""
        return self.shots is None

    def create_device(self):
        """Instantiate the configured PennyLane quantum device."""
        if self.backend == "default.qubit" and self.seed is not None:
            return qml.device(self.backend, wires=self.n_qubits, seed=self.seed)
        return qml.device(self.backend, wires=self.n_qubits)


@dataclass(frozen=True)
class CircuitDiagnostics:
    """Summary of quantum circuit resources reported by PennyLane specs."""

    device_name: str
    num_qubits: int
    gate_count: int
    circuit_depth: int
    gate_breakdown: dict[str, int]
    shots: int | None = None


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
class ReductionComparisonEntry:
    """Two-Stage benchmark metrics for a specific 4-feature reduction strategy."""

    reduction: str
    label: str
    detail: str
    metrics: EvaluationResult
    runtime_s: float
    y_prob: np.ndarray
    pca_explained_variance: float | None = None
    selected_indices: list[int] | None = None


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
    X_train: np.ndarray | None = None
    y_train: np.ndarray | None = None
    X_test: np.ndarray | None = None
    reduction: str = "pca"
    selected_feature_indices: list[int] | None = None
    reduction_comparison: list[ReductionComparisonEntry] = field(default_factory=list)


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


def _angles_from_standardized(z: np.ndarray) -> np.ndarray:
    """Smoothly map standardized 4D components into (-pi/2, pi/2) to avoid phase wrapping."""
    return (0.5 * np.pi) * np.tanh(0.5 * z)


def build_feature_reduction_pipeline(
    reduction: str = "pca",
    n_qubits: int = N_QUBITS,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Create a leak-free 4-feature reduction pipeline (PCA-4 or Mutual-Info-4)."""
    if reduction == "pca":
        reducer_step = ("pca", PCA(n_components=n_qubits, random_state=random_state))
    elif reduction == "mutual_info":
        mi_fn = partial(mutual_info_classif, random_state=random_state)
        reducer_step = ("mutual_info", SelectKBest(score_func=mi_fn, k=n_qubits))
    else:
        raise ValueError(
            f"Unsupported reduction={reduction!r}; expected one of {VALID_REDUCTION_MODES}."
        )

    return Pipeline(
        steps=[
            ("pre_pca_scaler", StandardScaler()),
            reducer_step,
            ("angle_scaler", StandardScaler()),
        ]
    )


def fit_quantum_feature_compressor(
    X_train: np.ndarray,
    X_test: np.ndarray | None = None,
    n_qubits: int = N_QUBITS,
    random_state: int = RANDOM_STATE,
    y_train: np.ndarray | None = None,
    reduction: str = "pca",
) -> tuple[np.ndarray, np.ndarray, Pipeline]:
    """Fit 4-feature reduction (PCA or Mutual-Info) strictly on training data and map angles."""
    if reduction == "mutual_info" and y_train is None:
        raise ValueError("y_train is required when reduction='mutual_info' to fit SelectKBest.")

    compressor = build_feature_reduction_pipeline(
        reduction=reduction,
        n_qubits=n_qubits,
        random_state=random_state,
    )
    Z_train = compressor.fit_transform(X_train, y_train)
    X_train_angles = _angles_from_standardized(Z_train)

    if X_test is None or len(X_test) == 0:
        X_test_angles = np.empty((0, n_qubits), dtype=float)
    else:
        Z_test = compressor.transform(X_test)
        X_test_angles = _angles_from_standardized(Z_test)

    return X_train_angles, X_test_angles, compressor


def build_quantum_kernel_components(
    n_qubits: int = N_QUBITS,
    n_layers: int = 2,
    device_name: str = "lightning.qubit",
    shots: int | None = None,
    seed: int | None = RANDOM_STATE,
    backend_config: QuantumBackendConfig | None = None,
):
    """Create the 4-qubit feature map, compute-uncompute QNode, and optional state QNode.

    When ``shots`` is set (shot-based QPU simulation), ``state_qnode`` returns ``None``
    because physical shot-based execution cannot access raw complex statevectors;
    callers degrade gracefully to compute-uncompute ``kernel_qnode`` evaluation.
    """
    cfg = backend_config or QuantumBackendConfig(
        backend=device_name,
        n_qubits=n_qubits,
        n_layers=n_layers,
        shots=shots,
        seed=seed,
    )
    dev = cfg.create_device()
    num_wires = cfg.n_qubits
    num_layers = cfg.n_layers

    def feature_map(x: np.ndarray) -> None:
        """Apply a 4-qubit ZZ-entangling quantum feature map."""
        for _ in range(num_layers):
            for wire in range(num_wires):
                qml.Hadamard(wires=wire)
                qml.RY(x[wire], wires=wire)
                qml.RZ(x[wire], wires=wire)
            for wire in range(num_wires):
                next_wire = (wire + 1) % num_wires
                phi = x[wire] * x[next_wire]
                qml.CNOT(wires=[wire, next_wire])
                qml.RZ(phi, wires=next_wire)
                qml.CNOT(wires=[wire, next_wire])

    @qml.qnode(dev)
    def _base_kernel_qnode(x1: np.ndarray, x2: np.ndarray):
        feature_map(x1)
        qml.adjoint(feature_map)(x2)
        return qml.probs(wires=range(num_wires))

    if cfg.shots is not None:
        kernel_qnode = qml.set_shots(_base_kernel_qnode, shots=int(cfg.shots))
        state_qnode = None
    else:
        kernel_qnode = _base_kernel_qnode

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
    shots: int | None = None,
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
        shots=shots,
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
    if state_qnode is None:
        # Shot-based execution has no direct statevector access; degrade gracefully to QNode.
        if mode not in ("auto", "qnode", "statevector"):
            raise ValueError(f"Unsupported kernel mode: {mode}")
        selected_mode = "qnode"
    elif mode == "auto":
        selected_mode = "statevector"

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


class Stage2QuantumSVM:
    """4-qubit QSVM that caches fitted training embeddings & statevectors after ``fit()``.

    During ``fit(X_train, y_train)``, fits the 4-feature compressor strictly on
    ``(X_train, y_train)``, caches the 4D angle embeddings (``train_embeddings_``)
    and quantum statevectors (``train_statevectors_``), evaluates the
    ``N_train x N_train`` Gram matrix once, and trains ``SVC(kernel="precomputed")``.
    Subsequent inference calls (``compute_test_kernel``, ``predict_proba``,
    ``predict``) on new test batches compute only ``N_test x N_train`` overlaps
    against the cached training statevectors/embeddings without recomputing
    ``N_train x N_train`` kernels.
    """

    def __init__(
        self,
        n_qubits: int = N_QUBITS,
        n_layers: int = 2,
        reduction: str = "pca",
        kernel_mode: str = "auto",
        device_name: str = "lightning.qubit",
        shots: int | None = None,
        backend_config: QuantumBackendConfig | None = None,
        random_state: int = RANDOM_STATE,
        quantum_kernel: Callable[[np.ndarray, np.ndarray], float] | None = None,
        state_qnode: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        if reduction not in VALID_REDUCTION_MODES:
            raise ValueError(
                f"Unsupported reduction={reduction!r}; expected one of {VALID_REDUCTION_MODES}."
            )
        resolved_cfg = backend_config or QuantumBackendConfig(
            backend=device_name,
            n_qubits=n_qubits,
            n_layers=n_layers,
            shots=shots,
            seed=random_state,
        )
        self.backend_config = resolved_cfg
        self.n_qubits = resolved_cfg.n_qubits
        self.n_layers = resolved_cfg.n_layers
        self.reduction = reduction
        self.kernel_mode = kernel_mode
        self.device_name = resolved_cfg.backend
        self.shots = resolved_cfg.shots
        self.random_state = random_state
        self._quantum_kernel = quantum_kernel
        self._state_qnode = state_qnode if resolved_cfg.is_analytic else None

        self.compressor_: Pipeline | None = None
        self.train_embeddings_: np.ndarray | None = None
        self.train_statevectors_: np.ndarray | None = None
        self._train_statevectors_conj_T: np.ndarray | None = None
        self.statevector_cache_active_: bool = False
        self.K_train_: np.ndarray | None = None
        self.svc_: SVC | None = None
        self.resolved_kernel_mode_: str | None = None
        self.pca_explained_variance_: float | None = None
        self.selected_feature_indices_: list[int] | None = None
        self.train_gram_computations_: int = 0
        self.test_overlap_calls_: int = 0
        self.last_test_overlap_shape_: tuple[int, int] | None = None

    def _ensure_quantum_backends(self) -> None:
        if self._quantum_kernel is None or (
            self.backend_config.is_analytic and self._state_qnode is None
        ):
            _, _, state_qnode, quantum_kernel = build_quantum_kernel_components(
                backend_config=self.backend_config
            )
            self._state_qnode = state_qnode
            self._quantum_kernel = quantum_kernel

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> Stage2QuantumSVM:
        """Fit 4-feature compressor, cache training embeddings/statevectors, and fit SVC."""
        self._ensure_quantum_backends()
        assert self._quantum_kernel is not None

        X_tr_arr = np.asarray(X_train, dtype=float)
        y_tr_arr = np.asarray(y_train, dtype=int)
        n_train = len(X_tr_arr)

        X_train_q, _, compressor = fit_quantum_feature_compressor(
            X_tr_arr,
            None,
            n_qubits=self.n_qubits,
            random_state=self.random_state,
            y_train=y_tr_arr,
            reduction=self.reduction,
        )
        self.compressor_ = compressor
        self.train_embeddings_ = X_train_q

        if self.reduction == "pca":
            self.pca_explained_variance_ = float(
                np.sum(compressor.named_steps["pca"].explained_variance_ratio_)
            )
            self.selected_feature_indices_ = None
        else:
            self.pca_explained_variance_ = None
            selector = compressor.named_steps["mutual_info"]
            self.selected_feature_indices_ = selector.get_support(indices=True).astype(int).tolist()

        if self.kernel_mode not in ("auto", "qnode", "statevector"):
            raise ValueError(f"Unsupported kernel mode: {self.kernel_mode}")

        if not self.backend_config.is_analytic or self._state_qnode is None:
            # Finite-shot execution cannot cache complex statevectors; degrade gracefully
            # to cached 4D angle embeddings + pairwise shot-sampled kernel_qnode overlaps.
            selected_mode = "qnode"
        elif self.kernel_mode == "auto":
            selected_mode = "statevector"
        else:
            selected_mode = self.kernel_mode
        self.resolved_kernel_mode_ = selected_mode

        if selected_mode == "statevector":
            assert self._state_qnode is not None
            train_states = np.vstack([self._state_qnode(x) for x in X_train_q])
            self.train_statevectors_ = train_states
            self._train_statevectors_conj_T = train_states.conj().T
            self.statevector_cache_active_ = True
            K_train = np.abs(train_states @ self._train_statevectors_conj_T) ** 2
            K_train = 0.5 * (K_train + K_train.T)
            np.fill_diagonal(K_train, 1.0)
        else:
            self.train_statevectors_ = None
            self._train_statevectors_conj_T = None
            self.statevector_cache_active_ = False
            K_train = compute_kernel_matrix_qnode(
                X_train_q, X_train_q, self._quantum_kernel, symmetric=True
            )

        self.K_train_ = np.clip(np.real(K_train), 0.0, 1.0)
        self.train_gram_computations_ += 1

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            svc = SVC(
                kernel="precomputed",
                class_weight="balanced",
                probability=True,
                random_state=self.random_state,
            )
            svc.fit(self.K_train_, y_tr_arr)
        self.svc_ = svc
        return self

    def encode_angles(self, X: np.ndarray) -> np.ndarray:
        """Project a feature batch into 4D rotation angles using the fitted compressor."""
        if self.compressor_ is None:
            raise RuntimeError("Stage2QuantumSVM must be fitted before calling encode_angles().")
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        if len(X_arr) == 0:
            return np.empty((0, self.n_qubits), dtype=float)
        Z = self.compressor_.transform(X_arr)
        return _angles_from_standardized(Z)

    def compute_test_kernel(self, X_test: np.ndarray) -> np.ndarray:
        """Compute only ``N_test x N_train`` overlaps against cached training states/embeddings."""
        if self.train_embeddings_ is None or self.resolved_kernel_mode_ is None:
            raise RuntimeError("Stage2QuantumSVM must be fitted before calling compute_test_kernel().")
        assert self._quantum_kernel is not None

        X_test_q = self.encode_angles(X_test)
        n_test = len(X_test_q)
        n_train = len(self.train_embeddings_)
        self.test_overlap_calls_ += 1
        self.last_test_overlap_shape_ = (n_test, n_train)

        if n_test == 0:
            return np.empty((0, n_train), dtype=float)

        if self.resolved_kernel_mode_ == "statevector":
            assert self._state_qnode is not None and self._train_statevectors_conj_T is not None
            test_states = np.vstack([self._state_qnode(x) for x in X_test_q])
            K_test = np.abs(test_states @ self._train_statevectors_conj_T) ** 2
        else:
            K_test = compute_kernel_matrix_qnode(
                X_test_q,
                self.train_embeddings_,
                self._quantum_kernel,
                symmetric=False,
            )
        return np.clip(np.real(K_test), 0.0, 1.0)

    def decision_function(self, X_test: np.ndarray) -> np.ndarray:
        """Compute signed Stage-2 QSVM RKHS hyperplane decision margin for ``X_test``."""
        if self.svc_ is None:
            raise RuntimeError("Stage2QuantumSVM must be fitted before calling decision_function().")
        K_test = self.compute_test_kernel(X_test)
        if len(K_test) == 0:
            return np.empty((0,), dtype=float)
        return np.asarray(self.svc_.decision_function(K_test), dtype=float).ravel()

    def predict_proba_and_margin(self, X_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute fraud probabilities and QSVM decision margins in a single kernel pass."""
        if self.svc_ is None:
            raise RuntimeError(
                "Stage2QuantumSVM must be fitted before calling predict_proba_and_margin()."
            )
        K_test = self.compute_test_kernel(X_test)
        if len(K_test) == 0:
            return np.empty((0,), dtype=float), np.empty((0,), dtype=float)
        probs = np.asarray(self.svc_.predict_proba(K_test)[:, 1], dtype=float).ravel()
        margins = np.asarray(self.svc_.decision_function(K_test), dtype=float).ravel()
        return probs, margins

    def predict_proba(self, X_test: np.ndarray) -> np.ndarray:
        """Predict class probabilities for ``X_test`` using cached training states/embeddings."""
        if self.svc_ is None:
            raise RuntimeError("Stage2QuantumSVM must be fitted before calling predict_proba().")
        K_test = self.compute_test_kernel(X_test)
        if len(K_test) == 0:
            return np.empty((0, 2), dtype=float)
        return self.svc_.predict_proba(K_test)

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """Predict binary labels for ``X_test`` using cached training states/embeddings."""
        if self.svc_ is None:
            raise RuntimeError("Stage2QuantumSVM must be fitted before calling predict().")
        K_test = self.compute_test_kernel(X_test)
        if len(K_test) == 0:
            return np.empty((0,), dtype=int)
        return self.svc_.predict(K_test)


def extract_stage1_linear_coef(classical_stage1: Any) -> np.ndarray | None:
    """Extract 1D linear feature weights from LogisticRegression, CalibratedClassifierCV, or SoftVotingEnsemble."""
    if hasattr(classical_stage1, "lr_estimator"):
        return extract_stage1_linear_coef(classical_stage1.lr_estimator)

    if hasattr(classical_stage1, "coef_"):
        return np.asarray(classical_stage1.coef_, dtype=float).ravel()

    if hasattr(classical_stage1, "calibrated_classifiers_"):
        coefs = [
            np.asarray(cc.estimator.coef_, dtype=float).ravel()
            for cc in classical_stage1.calibrated_classifiers_
            if hasattr(cc, "estimator") and hasattr(cc.estimator, "coef_")
        ]
        if coefs:
            return np.mean(np.vstack(coefs), axis=0)

    if hasattr(classical_stage1, "named_steps"):
        for step in reversed(list(classical_stage1.named_steps.values())):
            extracted = extract_stage1_linear_coef(step)
            if extracted is not None:
                return extracted

    return None


def compute_stage1_top_feature_reasons(
    x_scaled: np.ndarray,
    coef: np.ndarray | None = None,
    feature_names: list[str] | None = None,
    top_k: int = 3,
) -> list[str]:
    """Rank top ``top_k`` Stage-1 features by ``|coef_i * x_scaled_i|`` with direction/value."""
    x_vec = np.asarray(x_scaled, dtype=float).ravel()
    n_feat = len(x_vec)
    if n_feat == 0 or top_k <= 0:
        return []

    if feature_names is not None and len(feature_names) == n_feat:
        names = list(feature_names)
    elif n_feat == len(DEFAULT_CREDITCARD_FEATURE_NAMES):
        names = DEFAULT_CREDITCARD_FEATURE_NAMES
    else:
        names = [f"feature_{i}" for i in range(n_feat)]

    if coef is not None and len(np.asarray(coef).ravel()) == n_feat:
        weights = np.asarray(coef, dtype=float).ravel()
    else:
        weights = np.ones(n_feat, dtype=float)

    contribs = weights * x_vec
    abs_contribs = np.abs(contribs)
    # Deterministic tie-breaking by ascending feature index.
    order = np.lexsort((np.arange(n_feat), -abs_contribs))[: min(top_k, n_feat)]

    reasons: list[str] = []
    for rank, idx in enumerate(order, start=1):
        fname = names[int(idx)]
        c_val = float(contribs[int(idx)])
        x_val = float(x_vec[int(idx)])
        if c_val > 1e-12:
            direction = "+fraud"
        elif c_val < -1e-12:
            direction = "-legit"
        else:
            direction = "neutral"
        reasons.append(
            f"STAGE1_TOP{rank}_{fname}:direction={direction},"
            f"contrib={c_val:+.4f},x_scaled={x_val:+.4f}"
        )
    return reasons


def build_dispute_reason_codes(
    x_scaled: np.ndarray,
    classical_prob: float,
    low_band: float,
    high_band: float,
    escalated: bool,
    fallback_used: bool,
    stage1_coef: np.ndarray | None = None,
    feature_names: list[str] | None = None,
    qsvm_decision_margin: float | None = None,
    fraud_prob: float | None = None,
    threshold: float | None = None,
    shadow_mode: bool = False,
    top_k_features: int = 3,
) -> list[str]:
    """Assemble dispute-auditable per-transaction reason codes across Stage 1 and Stage 2."""
    codes: list[str] = []

    if not escalated:
        codes.append("FAST_PATH_LOW_RISK" if classical_prob < low_band else "FAST_PATH_HIGH_RISK")
    elif fallback_used:
        codes.append("GRAY_ZONE_ESCALATED")
        codes.append("STAGE2_FALLBACK_TO_CLASSICAL")
    else:
        codes.append("GRAY_ZONE_QSVM_SCORED")

    if fraud_prob is not None and threshold is not None:
        if fraud_prob >= threshold:
            codes.append("ABOVE_COST_TUNED_THRESHOLD")
        else:
            codes.append("BELOW_COST_TUNED_THRESHOLD")

    codes.extend(
        compute_stage1_top_feature_reasons(
            x_scaled=x_scaled,
            coef=stage1_coef,
            feature_names=feature_names,
            top_k=top_k_features,
        )
    )

    if (
        escalated
        and not fallback_used
        and qsvm_decision_margin is not None
        and np.isfinite(qsvm_decision_margin)
    ):
        codes.append(f"qsvm_decision_margin={float(qsvm_decision_margin):+.4f}")

    if shadow_mode:
        codes.append("SHADOW_MODE_AUDIT")

    return codes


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


def format_reduction_comparison_table(
    comparisons: list[ReductionComparisonEntry],
) -> str:
    """Format a side-by-side PCA-4 vs. Mutual-Info-4 Two-Stage comparison table."""
    headers = [
        "Two-Stage Reduction",
        "Train-Fold Fit Details",
        "PR-AUC",
        "Recall",
        "F1",
        "Precision",
        "ROC-AUC",
        "Runtime_s",
    ]
    str_rows = [
        [
            comp.label,
            comp.detail,
            f"{comp.metrics.pr_auc:.4f}",
            f"{comp.metrics.recall:.4f}",
            f"{comp.metrics.f1:.4f}",
            f"{comp.metrics.precision:.4f}",
            f"{comp.metrics.roc_auc:.4f}",
            f"{comp.runtime_s:.4f}",
        ]
        for comp in comparisons
    ]
    widths = [
        max(len(headers[col]), *(len(r[col]) for r in str_rows))
        for col in range(len(headers))
    ]

    def _fmt(values: list[str]) -> str:
        return " | ".join(
            val.ljust(widths[i]) if i in (0, 1) else val.rjust(widths[i])
            for i, val in enumerate(values)
        )

    sep = "-+-".join("-" * w for w in widths)
    return "\n".join([_fmt(headers), sep, *(_fmt(r) for r in str_rows)])


def verify_smoke_test_outputs(
    X_train_q: np.ndarray,
    X_test_q: np.ndarray,
    X_test_sub: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    K_train: np.ndarray,
    K_test: np.ndarray,
    K_test_routed: np.ndarray,
    routed_mask: np.ndarray,
    stage2_model: Stage2QuantumSVM,
    quantum_kernel,
    state_qnode,
    suite: BenchmarkSuiteResult,
) -> None:
    """Assert tensor shapes, kernel validity, Stage-2 statevector caching, and reductions."""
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

    if n_train >= 2 and n_test >= 1 and state_qnode is not None:
        qnode_val = quantum_kernel(X_test_q[0], X_train_q[0])
        psi_a = state_qnode(X_test_q[0])
        psi_b = state_qnode(X_train_q[0])
        sv_val = float(np.abs(np.vdot(psi_a, psi_b)) ** 2)
        assert abs(qnode_val - sv_val) < 1e-6, (
            f"QNode ({qnode_val:.8f}) and statevector ({sv_val:.8f}) kernels disagree"
        )

    # Verify Stage-2 statevector/embedding caching: inference on new test batches
    # computes only N_batch x N_train overlaps without recomputing N_train x N_train.
    assert stage2_model.train_embeddings_ is not None
    assert stage2_model.train_embeddings_.shape == (n_train, N_QUBITS)
    if stage2_model.resolved_kernel_mode_ == "statevector":
        assert stage2_model.train_statevectors_ is not None
        assert stage2_model.train_statevectors_.shape == (n_train, 2**N_QUBITS)

    gram_count_before = stage2_model.train_gram_computations_
    assert gram_count_before == 1, f"Expected 1 train Gram fit, got {gram_count_before}"
    batch_a = X_test_sub[:5]
    batch_b = X_test_sub[5:12]
    probs_a = stage2_model.predict_proba(batch_a)[:, 1]
    assert stage2_model.last_test_overlap_shape_ == (len(batch_a), n_train)
    probs_b = stage2_model.predict_proba(batch_b)[:, 1]
    assert stage2_model.last_test_overlap_shape_ == (len(batch_b), n_train)
    probs_ab = stage2_model.predict_proba(X_test_sub[:12])[:, 1]
    assert stage2_model.train_gram_computations_ == gram_count_before, (
        "Stage2QuantumSVM recomputed N_train x N_train kernel during test batch inference!"
    )
    assert np.allclose(np.concatenate([probs_a, probs_b]), probs_ab, atol=1e-10) or (
        stage2_model.shots is not None
    ), "Cached batch inference disagreed with combined batch inference"

    # Verify both PCA-4 and Mutual-Info-4 reduction comparisons are populated and valid.
    assert len(suite.reduction_comparison) == 2
    modes_present = {c.reduction for c in suite.reduction_comparison}
    assert modes_present == {"pca", "mutual_info"}
    for comp in suite.reduction_comparison:
        assert 0.0 <= comp.metrics.pr_auc <= 1.0
        assert 0.0 <= comp.metrics.recall <= 1.0
        assert 0.0 <= comp.metrics.f1 <= 1.0
        if comp.reduction == "mutual_info":
            assert comp.selected_indices is not None and len(comp.selected_indices) == N_QUBITS

    assert 0.0 <= suite.prefilter.escalation_rate <= 1.0
    assert suite.prefilter.low_thresh < suite.prefilter.high_thresh

    for entry in suite.entries:
        m = entry.metrics
        assert m.tp + m.tn + m.fp + m.fn == n_test
        assert 0.0 <= m.roc_auc <= 1.0
        assert 0.0 <= m.pr_auc <= 1.0
        assert np.all(np.isfinite(entry.y_prob))
        assert np.all((entry.y_prob >= -1e-9) & (entry.y_prob <= 1.0 + 1e-9))


def _evaluate_two_stage_for_reduction(
    reduction_mode: str,
    X_train_sub: np.ndarray,
    y_train_sub: np.ndarray,
    X_test_sub: np.ndarray,
    y_test_sub: np.ndarray,
    p_test_pre: np.ndarray,
    routed_mask: np.ndarray,
    prefilter_elapsed: float,
    feature_names: list[str],
    backend_config: QuantumBackendConfig,
    kernel_mode: str,
    quantum_kernel,
    state_qnode,
    random_state: int,
) -> tuple[ReductionComparisonEntry, Stage2QuantumSVM, np.ndarray]:
    """Fit cached Stage-2 QSVM for ``reduction_mode`` and score routed test transactions."""
    t_stage2 = time.perf_counter()
    qsvm_stage2 = Stage2QuantumSVM(
        reduction=reduction_mode,
        kernel_mode=kernel_mode,
        backend_config=backend_config,
        random_state=random_state,
        quantum_kernel=quantum_kernel,
        state_qnode=state_qnode,
    ).fit(X_train_sub, y_train_sub)

    K_test_routed = qsvm_stage2.compute_test_kernel(X_test_sub[routed_mask])
    p_two_stage = p_test_pre.copy()
    if np.any(routed_mask):
        assert qsvm_stage2.svc_ is not None
        p_qsvm_routed = qsvm_stage2.svc_.predict_proba(K_test_routed)[:, 1]
        p_two_stage[routed_mask] = 0.5 * p_test_pre[routed_mask] + 0.5 * p_qsvm_routed

    y_pred_two_stage = (p_two_stage >= 0.5).astype(int)
    total_elapsed = prefilter_elapsed + (time.perf_counter() - t_stage2)

    if reduction_mode == "pca":
        label = "PCA-4"
        pca_var = float(qsvm_stage2.pca_explained_variance_ or 0.0)
        detail = f"PCA(4) var={100.0 * pca_var:.2f}%"
    else:
        label = "Mutual-Info-4"
        idx_list = qsvm_stage2.selected_feature_indices_ or []
        col_names = [
            feature_names[i] if 0 <= i < len(feature_names) else f"f{i}"
            for i in idx_list
        ]
        detail = f"SelectKBest(k=4): {','.join(col_names)}"

    comp_entry = ReductionComparisonEntry(
        reduction=reduction_mode,
        label=label,
        detail=detail,
        metrics=evaluate_model(
            f"Two-Stage ({label})",
            y_test_sub,
            y_pred_two_stage,
            p_two_stage,
        ),
        runtime_s=total_elapsed,
        y_prob=p_two_stage,
        pca_explained_variance=qsvm_stage2.pca_explained_variance_,
        selected_indices=qsvm_stage2.selected_feature_indices_,
    )
    return comp_entry, qsvm_stage2, K_test_routed


def run_benchmark_suite(
    data_path: Path = DEFAULT_DATA_PATH,
    smoke_test: bool = False,
    train_samples: int | None = None,
    test_samples: int | None = None,
    n_layers: int = 2,
    kernel_mode: str = "auto",
    device_name: str = "lightning.qubit",
    shots: int | None = None,
    backend_config: QuantumBackendConfig | None = None,
    low_thresh: float | None = None,
    high_thresh: float | None = None,
    reduction: str = "pca",
    random_state: int = RANDOM_STATE,
) -> BenchmarkSuiteResult:
    """Evaluate classical baselines, standalone QSVM, and Two-Stage QSVM on shared splits."""
    if reduction not in VALID_REDUCTION_MODES:
        raise ValueError(
            f"Unsupported reduction={reduction!r}; expected one of {VALID_REDUCTION_MODES}."
        )

    train_samples = train_samples or 350
    test_samples = test_samples or 150
    min_train_pos = max(4, int(round(0.06 * train_samples)))
    min_test_pos = max(2, int(round(0.06 * test_samples)))

    X, y, source = load_fraud_dataset(data_path=data_path, random_state=random_state)
    feature_names = list(X.columns)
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

    resolved_backend = backend_config or QuantumBackendConfig(
        backend=device_name,
        n_qubits=N_QUBITS,
        n_layers=n_layers,
        shots=shots,
        seed=random_state,
    )
    _, kernel_qnode, state_qnode, quantum_kernel = build_quantum_kernel_components(
        backend_config=resolved_backend
    )
    diagnostics = inspect_circuit_diagnostics(
        kernel_qnode,
        n_qubits=resolved_backend.n_qubits,
        device_name=resolved_backend.backend,
        shots=resolved_backend.shots,
    )

    # Standalone 4-qubit QSVM (uses cached training statevectors/embeddings from fit())
    q_start = time.perf_counter()
    qsvm_standalone = Stage2QuantumSVM(
        reduction=reduction,
        kernel_mode=kernel_mode,
        backend_config=resolved_backend,
        random_state=random_state,
        quantum_kernel=quantum_kernel,
        state_qnode=state_qnode,
    ).fit(X_train_sub, y_train_sub)
    K_test = qsvm_standalone.compute_test_kernel(X_test_sub)
    assert qsvm_standalone.svc_ is not None
    y_pred_q = qsvm_standalone.svc_.predict(K_test)
    y_prob_q = qsvm_standalone.svc_.predict_proba(K_test)[:, 1]
    q_elapsed = time.perf_counter() - q_start

    standalone_name = (
        "QSVM (4-qubit ZZ)"
        if reduction == "pca"
        else "QSVM (4-qubit ZZ, Mutual-Info-4)"
    )
    entries.append(
        BenchmarkEntry(
            metrics=evaluate_model(standalone_name, y_test_sub, y_pred_q, y_prob_q),
            runtime_s=q_elapsed,
            y_prob=y_prob_q,
        )
    )

    # Two-Stage pipeline: Stage-1 classical pre-filter -> cached Stage-2 QSVM
    pre_start = time.perf_counter()
    prefilter, resolved_low, resolved_high = fit_classical_prefilter_and_band(
        X_train_sub,
        y_train_sub,
        low_thresh=low_thresh,
        high_thresh=high_thresh,
        random_state=random_state,
    )
    p_test_pre = prefilter.predict_proba(X_test_sub)[:, 1]
    routed_mask = (p_test_pre >= resolved_low) & (p_test_pre <= resolved_high)
    prefilter_elapsed = time.perf_counter() - pre_start

    # Evaluate both PCA-4 and Mutual-Info-4 (each fitted strictly on X_train_sub, y_train_sub)
    comparison_by_mode: dict[str, tuple[ReductionComparisonEntry, Stage2QuantumSVM, np.ndarray]] = {}
    for red_mode in VALID_REDUCTION_MODES:
        comparison_by_mode[red_mode] = _evaluate_two_stage_for_reduction(
            reduction_mode=red_mode,
            X_train_sub=X_train_sub,
            y_train_sub=y_train_sub,
            X_test_sub=X_test_sub,
            y_test_sub=y_test_sub,
            p_test_pre=p_test_pre,
            routed_mask=routed_mask,
            prefilter_elapsed=prefilter_elapsed,
            feature_names=feature_names,
            backend_config=resolved_backend,
            kernel_mode=kernel_mode,
            quantum_kernel=quantum_kernel,
            state_qnode=state_qnode,
            random_state=random_state,
        )

    active_comp, active_stage2, active_K_routed = comparison_by_mode[reduction]
    two_stage_name = (
        "Two-Stage (Pre-Filter + QSVM)"
        if reduction == "pca"
        else "Two-Stage (Pre-Filter + QSVM, Mutual-Info-4)"
    )
    y_pred_active = (active_comp.y_prob >= 0.5).astype(int)
    entries.append(
        BenchmarkEntry(
            metrics=evaluate_model(
                two_stage_name,
                y_test_sub,
                y_pred_active,
                active_comp.y_prob,
            ),
            runtime_s=active_comp.runtime_s,
            y_prob=active_comp.y_prob,
        )
    )

    pca_var = float(comparison_by_mode["pca"][0].pca_explained_variance or 0.0)
    reduction_comparison = [comparison_by_mode[m][0] for m in VALID_REDUCTION_MODES]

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
        kernel_mode_standalone=str(qsvm_standalone.resolved_kernel_mode_),
        kernel_mode_two_stage=str(active_stage2.resolved_kernel_mode_),
        diagnostics=diagnostics,
        prefilter=prefilter_summary,
        entries=entries,
        y_test=y_test_sub,
        kernel_qnode=kernel_qnode,
        X_train=X_train_sub,
        y_train=y_train_sub,
        X_test=X_test_sub,
        reduction=reduction,
        selected_feature_indices=active_stage2.selected_feature_indices_,
        reduction_comparison=reduction_comparison,
    )

    if smoke_test:
        assert qsvm_standalone.train_embeddings_ is not None
        assert qsvm_standalone.K_train_ is not None
        verify_smoke_test_outputs(
            X_train_q=qsvm_standalone.train_embeddings_,
            X_test_q=qsvm_standalone.encode_angles(X_test_sub),
            X_test_sub=X_test_sub,
            y_train=y_train_sub,
            y_test=y_test_sub,
            K_train=qsvm_standalone.K_train_,
            K_test=K_test,
            K_test_routed=active_K_routed,
            routed_mask=routed_mask,
            stage2_model=active_stage2,
            quantum_kernel=quantum_kernel,
            state_qnode=state_qnode,
            suite=suite,
        )

    return suite


def print_benchmark_summary(suite: BenchmarkSuiteResult, header: str) -> pd.DataFrame:
    """Print dataset details, pre-filter routing, circuit specs, table, and PCA vs MI-4."""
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
    reduction_note = (
        f"PCA-4 var={100.0 * suite.pca_explained_variance:.2f}%"
        if suite.reduction == "pca"
        else f"Mutual-Info-4 indices={suite.selected_feature_indices}"
    )
    print(
        f"QSVM reduction      : mode={suite.reduction} ({reduction_note}) | "
        f"kernel modes: standalone={suite.kernel_mode_standalone}, "
        f"two-stage={suite.kernel_mode_two_stage}"
    )
    print(
        f"Pre-filter routing  : band=[{pf.low_thresh:.4f}, {pf.high_thresh:.4f}] | "
        f"escalated={pf.routed_count}/{pf.test_count} "
        f"({100.0 * pf.escalation_rate:.2f}%)"
    )
    shots_label = "None (analytic)" if diag.shots is None else str(diag.shots)
    print(
        f"Circuit diagnostics : device={diag.device_name}, "
        f"shots={shots_label}, "
        f"qubits={diag.num_qubits}, "
        f"gate_count={diag.gate_count}, "
        f"circuit_depth={diag.circuit_depth}"
    )
    print(f"Gate breakdown      : {diag.gate_breakdown}")
    print()
    print(format_benchmark_table(df))

    if suite.reduction_comparison:
        print()
        print("=== Two-Stage 4-Feature Reduction Comparison (PCA-4 vs. Mutual-Info-4) ===")
        print(format_reduction_comparison_table(suite.reduction_comparison))

    return df


def run_qsvm(
    data_path: Path = DEFAULT_DATA_PATH,
    smoke_test: bool = False,
    train_samples: int | None = None,
    test_samples: int | None = None,
    n_layers: int = 2,
    kernel_mode: str = "auto",
    device_name: str = "lightning.qubit",
    shots: int | None = None,
    low_thresh: float | None = None,
    high_thresh: float | None = None,
    reduction: str = "pca",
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
        shots=shots,
        low_thresh=low_thresh,
        high_thresh=high_thresh,
        reduction=reduction,
        random_state=random_state,
    )
    mode_label = "SMOKE TEST" if smoke_test else "FULL BENCHMARK"
    print_benchmark_summary(
        suite,
        header=f"Unisys Challenge 07 — QSVM + Classical Pre-Filter ({mode_label})",
    )
    if smoke_test:
        print(
            "\nSmoke checks        : PASSED "
            "(shapes, kernel bounds/symmetry, Stage-2 statevector cache, PCA-4 vs MI-4, metrics)"
        )
    return suite


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="4-qubit PennyLane QSVM and Two-Stage Pre-Filter for Unisys Challenge 07."
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast stratified smoke test verifying shapes, kernels, caching, and reductions.",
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
        "--reduction",
        choices=list(VALID_REDUCTION_MODES),
        default="pca",
        help="4-feature reduction strategy fitted strictly on training folds (default: pca).",
    )
    parser.add_argument(
        "--device",
        "--backend",
        dest="device",
        default="lightning.qubit",
        help="PennyLane backend name: lightning.qubit or default.qubit (default: lightning.qubit).",
    )
    parser.add_argument(
        "--shots",
        type=int,
        default=None,
        help="Optional measurement shots (e.g., 1024 on default.qubit; default: None analytic).",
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
        shots=args.shots,
        low_thresh=args.low_thresh,
        high_thresh=args.high_thresh,
        reduction=args.reduction,
    )


if __name__ == "__main__":
    main()
