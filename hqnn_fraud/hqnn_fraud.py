"""Hybrid Quantum Neural Network (HQNN) for Unisys Challenge 07.

Reuses the leak-free data loading and RobustScaler split pipeline from
``data_and_baselines.py``, compresses scaled features to 4 dimensions using a
train-only 4-feature reduction pipeline (``reduction="pca"`` via ``PCA(4)`` or
``reduction="mutual_info"`` via ``SelectKBest(mutual_info_classif, k=4)`` fitted
strictly on training folds) followed by ``StandardScaler -> tanh`` angle mapping,
evaluates a 4-qubit PennyLane ZZ-style trainable variational quantum circuit
integrated into a PyTorch neural network, and benchmarks:
  1. Standalone classical baselines (Logistic Regression, Random Forest)
  2. Standalone 4-qubit HQNN
  3. Two-Stage (Classical Pre-Filter + Selective 4-qubit HQNN) pipeline, with a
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
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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

# Set random seeds for reproducibility
torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)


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
    """Complete outputs from running baselines, standalone HQNN, and Two-Stage HQNN."""

    source: str
    train_samples: int
    train_fraud: int
    test_samples: int
    test_fraud: int
    pca_explained_variance: float
    diagnostics: CircuitDiagnostics
    prefilter: PreFilterSummary
    entries: list[BenchmarkEntry]
    y_test: np.ndarray
    quantum_qnode: object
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


def build_hqnn_circuit(
    n_qubits: int = N_QUBITS,
    n_layers: int = 2,
    device_name: str = "lightning.qubit",
    shots: int | None = None,
    seed: int | None = RANDOM_STATE,
    backend_config: QuantumBackendConfig | None = None,
):
    """Create the 4-qubit ZZ-style trainable variational quantum circuit and QNode.

    The circuit uses angle embedding followed by trainable variational layers
    using PennyLane's BasicEntanglerLayers for proper batch handling.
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

    @qml.qnode(dev)
    def hqnn_qnode(inputs, weights):
        """HQNN circuit with angle embedding and trainable variational layers."""
        qml.AngleEmbedding(inputs, wires=range(num_wires), rotation="Y")
        qml.BasicEntanglerLayers(weights, wires=range(num_wires))
        return [qml.expval(qml.PauliZ(wires=i)) for i in range(num_wires)]

    weight_shapes = {"weights": (num_layers, num_wires)}
    return hqnn_qnode, weight_shapes, dev


def inspect_circuit_diagnostics(
    quantum_qnode,
    n_qubits: int = N_QUBITS,
    device_name: str = "lightning.qubit",
    shots: int | None = None,
) -> CircuitDiagnostics:
    """Extract qubit count, total gate count, and depth using PennyLane specs."""
    sample = np.linspace(0.2, 1.4, n_qubits)
    sample_weights = np.zeros((2, n_qubits))
    specs = qml.specs(quantum_qnode)(sample, sample_weights)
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


class HybridQuantumClassifier(nn.Module):
    """Hybrid Quantum-Classical Neural Network with cached classical encoder.

    During ``fit(X_train, y_train)``, fits the 4-feature compressor strictly on
    ``(X_train, y_train)``, caches the encoder, and trains the quantum + classical
    network end-to-end. Subsequent inference calls (``predict_proba``, ``predict``)
    use the cached encoder for fast batch processing.
    """

    def __init__(
        self,
        n_qubits: int = N_QUBITS,
        n_layers: int = 2,
        reduction: str = "pca",
        device_name: str = "lightning.qubit",
        shots: int | None = None,
        backend_config: QuantumBackendConfig | None = None,
        random_state: int = RANDOM_STATE,
        learning_rate: float = 0.01,
        epochs: int = 50,
        batch_size: int = 32,
    ) -> None:
        super().__init__()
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
        self.device_name = resolved_cfg.backend
        self.shots = resolved_cfg.shots
        self.random_state = random_state
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size

        self.compressor_: Pipeline | None = None
        self.quantum_qnode_: object | None = None
        self.weight_shapes_: dict | None = None
        self.quantum_layer_: nn.Module | None = None
        self.classical_layer_: nn.Module | None = None
        self.pca_explained_variance_: float | None = None
        self.selected_feature_indices_: list[int] | None = None

    def _build_quantum_layer(self):
        """Build the quantum layer using PennyLane TorchLayer."""
        self.quantum_qnode_, self.weight_shapes_, _ = build_hqnn_circuit(
            backend_config=self.backend_config
        )
        self.quantum_layer_ = qml.qnn.TorchLayer(
            self.quantum_qnode_, self.weight_shapes_
        )
        self.classical_layer_ = nn.Linear(self.n_qubits, 1)

    def encode_angles(self, X: np.ndarray) -> np.ndarray:
        """Project a feature batch into 4D rotation angles using the fitted compressor."""
        if self.compressor_ is None:
            raise RuntimeError("HybridQuantumClassifier must be fitted before calling encode_angles().")
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        if len(X_arr) == 0:
            return np.empty((0, self.n_qubits), dtype=float)
        Z = self.compressor_.transform(X_arr)
        return _angles_from_standardized(Z)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> HybridQuantumClassifier:
        """Fit 4-feature compressor, cache encoder, and train hybrid network end-to-end."""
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

        if self.reduction == "pca":
            self.pca_explained_variance_ = float(
                np.sum(compressor.named_steps["pca"].explained_variance_ratio_)
            )
            self.selected_feature_indices_ = None
        else:
            self.pca_explained_variance_ = None
            selector = compressor.named_steps["mutual_info"]
            self.selected_feature_indices_ = selector.get_support(indices=True).astype(int).tolist()

        self._build_quantum_layer()

        # Convert to PyTorch tensors
        X_train_tensor = torch.FloatTensor(X_train_q)
        y_train_tensor = torch.FloatTensor(y_tr_arr).unsqueeze(1)

        # Calculate class weights for imbalanced data
        n_pos = int(y_tr_arr.sum())
        n_neg = n_train - n_pos
        pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32)

        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = optim.Adam(self.parameters(), lr=self.learning_rate)

        # Training loop
        patience = 10
        best_loss = float('inf')
        patience_counter = 0

        for epoch in range(self.epochs):
            self.train()
            epoch_loss = 0.0

            # Mini-batch training
            indices = torch.randperm(n_train)
            for i in range(0, n_train, self.batch_size):
                batch_idx = indices[i:i + self.batch_size]
                X_batch = X_train_tensor[batch_idx]
                y_batch = y_train_tensor[batch_idx]

                optimizer.zero_grad()
                quantum_out = self.quantum_layer_(X_batch)
                logits = self.classical_layer_(quantum_out)
                loss = criterion(logits, y_batch)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(batch_idx)

            epoch_loss /= n_train

            # Early stopping
            if epoch_loss < best_loss:
                best_loss = epoch_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    break

        return self

    def predict_proba(self, X_test: np.ndarray) -> np.ndarray:
        """Predict class probabilities for ``X_test`` using cached encoder."""
        if self.compressor_ is None or self.quantum_layer_ is None:
            raise RuntimeError("HybridQuantumClassifier must be fitted before calling predict_proba().")

        self.eval()
        with torch.no_grad():
            X_test_q = self.encode_angles(X_test)
            if len(X_test_q) == 0:
                return np.empty((0, 2), dtype=float)
            X_test_tensor = torch.FloatTensor(X_test_q)
            quantum_out = self.quantum_layer_(X_test_tensor)
            logits = self.classical_layer_(quantum_out)
            probs = torch.sigmoid(logits).cpu().numpy().ravel()
            # Convert to (n_samples, 2) format
            prob_neg = 1.0 - probs
            prob_pos = probs
            return np.column_stack([prob_neg, prob_pos])

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """Predict binary labels for ``X_test`` using cached encoder."""
        proba = self.predict_proba(X_test)
        if len(proba) == 0:
            return np.empty((0,), dtype=int)
        return (proba[:, 1] >= 0.5).astype(int)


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
            "Threshold": 0.50,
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
            f"{row['Threshold']:.4f}",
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
    random_state: int,
    learning_rate: float,
    epochs: int,
    batch_size: int,
) -> tuple[ReductionComparisonEntry, HybridQuantumClassifier]:
    """Fit cached Stage-2 HQNN for ``reduction_mode`` and score routed test transactions."""
    t_stage2 = time.perf_counter()
    hqnn_stage2 = HybridQuantumClassifier(
        reduction=reduction_mode,
        backend_config=backend_config,
        random_state=random_state,
        learning_rate=learning_rate,
        epochs=epochs,
        batch_size=batch_size,
    ).fit(X_train_sub, y_train_sub)

    p_two_stage = p_test_pre.copy()
    if np.any(routed_mask):
        p_hqnn_routed = hqnn_stage2.predict_proba(X_test_sub[routed_mask])[:, 1]
        p_two_stage[routed_mask] = 0.5 * p_test_pre[routed_mask] + 0.5 * p_hqnn_routed

    y_pred_two_stage = (p_two_stage >= 0.5).astype(int)
    total_elapsed = prefilter_elapsed + (time.perf_counter() - t_stage2)

    if reduction_mode == "pca":
        label = "PCA-4"
        pca_var = float(hqnn_stage2.pca_explained_variance_ or 0.0)
        detail = f"PCA(4) var={100.0 * pca_var:.2f}%"
    else:
        label = "Mutual-Info-4"
        idx_list = hqnn_stage2.selected_feature_indices_ or []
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
        pca_explained_variance=hqnn_stage2.pca_explained_variance_,
        selected_indices=hqnn_stage2.selected_feature_indices_,
    )
    return comp_entry, hqnn_stage2


def run_benchmark_suite(
    data_path: Path = DEFAULT_DATA_PATH,
    smoke_test: bool = False,
    train_samples: int | None = None,
    test_samples: int | None = None,
    n_layers: int = 2,
    device_name: str = "lightning.qubit",
    shots: int | None = None,
    backend_config: QuantumBackendConfig | None = None,
    low_thresh: float | None = None,
    high_thresh: float | None = None,
    reduction: str = "pca",
    learning_rate: float = 0.01,
    epochs: int = 50,
    batch_size: int = 32,
    random_state: int = RANDOM_STATE,
) -> BenchmarkSuiteResult:
    """Evaluate classical baselines, standalone HQNN, and Two-Stage HQNN on shared splits."""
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
    quantum_qnode, _, _ = build_hqnn_circuit(backend_config=resolved_backend)
    diagnostics = inspect_circuit_diagnostics(
        quantum_qnode,
        n_qubits=resolved_backend.n_qubits,
        device_name=resolved_backend.backend,
        shots=resolved_backend.shots,
    )

    # Standalone 4-qubit HQNN
    h_start = time.perf_counter()
    hqnn_standalone = HybridQuantumClassifier(
        reduction=reduction,
        backend_config=resolved_backend,
        random_state=random_state,
        learning_rate=learning_rate,
        epochs=epochs,
        batch_size=batch_size,
    ).fit(X_train_sub, y_train_sub)
    y_prob_h = hqnn_standalone.predict_proba(X_test_sub)[:, 1]
    y_pred_h = (y_prob_h >= 0.5).astype(int)
    h_elapsed = time.perf_counter() - h_start

    standalone_name = (
        "HQNN (4-qubit VQC)"
        if reduction == "pca"
        else "HQNN (4-qubit VQC, Mutual-Info-4)"
    )
    entries.append(
        BenchmarkEntry(
            metrics=evaluate_model(standalone_name, y_test_sub, y_pred_h, y_prob_h),
            runtime_s=h_elapsed,
            y_prob=y_prob_h,
        )
    )

    # Two-Stage pipeline: Stage-1 classical pre-filter -> cached Stage-2 HQNN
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
    comparison_by_mode: dict[str, tuple[ReductionComparisonEntry, HybridQuantumClassifier]] = {}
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
            random_state=random_state,
            learning_rate=learning_rate,
            epochs=epochs,
            batch_size=batch_size,
        )

    active_comp, active_stage2 = comparison_by_mode[reduction]
    two_stage_name = (
        "Two-Stage (Pre-Filter + HQNN)"
        if reduction == "pca"
        else "Two-Stage (Pre-Filter + HQNN, Mutual-Info-4)"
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
        diagnostics=diagnostics,
        prefilter=prefilter_summary,
        entries=entries,
        y_test=y_test_sub,
        quantum_qnode=quantum_qnode,
        X_train=X_train_sub,
        y_train=y_train_sub,
        X_test=X_test_sub,
        reduction=reduction,
        selected_feature_indices=active_stage2.selected_feature_indices_,
        reduction_comparison=reduction_comparison,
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
        f"HQNN reduction      : mode={suite.reduction} ({reduction_note})"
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


def run_hqnn(
    data_path: Path = DEFAULT_DATA_PATH,
    smoke_test: bool = False,
    train_samples: int | None = None,
    test_samples: int | None = None,
    n_layers: int = 2,
    device_name: str = "lightning.qubit",
    shots: int | None = None,
    low_thresh: float | None = None,
    high_thresh: float | None = None,
    reduction: str = "pca",
    learning_rate: float = 0.01,
    epochs: int = 50,
    batch_size: int = 32,
    random_state: int = RANDOM_STATE,
) -> BenchmarkSuiteResult:
    """Run the full HQNN + Pre-Filter suite and print summary diagnostics."""
    suite = run_benchmark_suite(
        data_path=data_path,
        smoke_test=smoke_test,
        train_samples=train_samples,
        test_samples=test_samples,
        n_layers=n_layers,
        device_name=device_name,
        shots=shots,
        low_thresh=low_thresh,
        high_thresh=high_thresh,
        reduction=reduction,
        learning_rate=learning_rate,
        epochs=epochs,
        batch_size=batch_size,
        random_state=random_state,
    )
    mode_label = "SMOKE TEST" if smoke_test else "FULL BENCHMARK"
    print_benchmark_summary(
        suite,
        header=f"Unisys Challenge 07 — HQNN + Classical Pre-Filter ({mode_label})",
    )
    return suite


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="4-qubit PennyLane HQNN and Two-Stage Pre-Filter for Unisys Challenge 07."
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast stratified smoke test.",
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
        help="Number of ZZ variational layers (default: 2).",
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
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.01,
        help="Learning rate for HQNN training (default: 0.01).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs (default: 50).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for training (default: 32).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_hqnn(
        smoke_test=args.smoke_test,
        train_samples=args.train_samples,
        test_samples=args.test_samples,
        n_layers=args.n_layers,
        device_name=args.device,
        shots=args.shots,
        low_thresh=args.low_thresh,
        high_thresh=args.high_thresh,
        reduction=args.reduction,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
