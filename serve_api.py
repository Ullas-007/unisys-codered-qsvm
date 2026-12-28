"""Lightweight FastAPI scoring service for the Two-Stage (Classical + QSVM) pipeline.

Exposes:
  - ``GET /health``: Readiness check reporting loaded model configuration.
  - ``POST /score``: Scores either a single transaction or a batch of transactions
    through ``score_with_fallback`` (gray-zone Stage-2 QSVM routing, strict timeout
    guard, and automatic fallback to calibrated Stage-1 classical probability).
    Returns ``{prediction, fraud_prob, stage_used, fallback_used, latency_ms, reason_codes}``
    (or ``{results: [...], ...}`` for batches) and supports ``shadow_mode=True``
    for non-blocking asynchronous logging to ``shadow_audit.jsonl``.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from contextlib import asynccontextmanager
import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import partial
import json
import logging
import math
import os
from pathlib import Path
import queue
import re
import threading
import time
from typing import Any, Callable

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
import joblib
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.preprocessing import RobustScaler
import uvicorn

from data_and_baselines import (
    DEFAULT_DATA_PATH,
    RANDOM_STATE,
    load_fraud_dataset,
    prepare_stratified_splits,
)
from field_guardrails import (
    VALID_STAGE1_MODELS,
    CircuitBreaker,
    SoftVotingEnsemble,
    compute_two_stage_oof_probabilities,
    fit_calibrated_classical_stage1,
    score_with_fallback,
    tune_threshold_for_cost,
)
from qsvm_fraud import (
    DEFAULT_CREDITCARD_FEATURE_NAMES,
    N_QUBITS,
    Stage2QuantumSVM,
    build_quantum_kernel_components,
    select_stratified_subset,
)

WORKSPACE_DIR = Path(__file__).resolve().parent
DEFAULT_ARTIFACT_PATH = WORKSPACE_DIR / "artifacts" / "two_stage_artifacts.joblib"
DEFAULT_SHADOW_AUDIT_PATH = WORKSPACE_DIR / "shadow_audit.jsonl"

FORBIDDEN_PII_KEYS: frozenset[str] = frozenset(
    {
        "card_number",
        "cardnumber",
        "card_num",
        "cc_number",
        "credit_card",
        "credit_card_number",
        "pan",
        "primary_account_number",
        "cvv",
        "cvc",
        "cvv2",
        "csc",
        "security_code",
        "pin",
        "expiry",
        "expiration",
        "exp_date",
        "ssn",
        "social_security",
        "social_security_number",
        "tax_id",
        "email",
        "email_address",
        "phone",
        "phone_number",
        "mobile",
        "name",
        "full_name",
        "first_name",
        "last_name",
        "cardholder",
        "cardholder_name",
        "address",
        "street",
        "zip",
        "zipcode",
        "postal_code",
        "dob",
        "date_of_birth",
        "iban",
        "routing_number",
        "account_number",
        "ip_address",
    }
)
CANONICAL_FEATURE_KEYS_LOWER: frozenset[str] = frozenset(
    name.lower() for name in DEFAULT_CREDITCARD_FEATURE_NAMES
)
DECLARED_REQUEST_KEYS: frozenset[str] = frozenset(
    {
        "features",
        "transaction",
        "transactions",
        "data",
        "inputs",
        "instances",
        "pre_scaled",
        "shadow_mode",
        "threshold",
        "low_band",
        "high_band",
        "timeout_s",
        "stage1_model",
        "transaction_id",
        "sample",
        "samples",
        "input",
        "records",
        "x",
        "values",
    }
)

logger = logging.getLogger("serve_api")


def _normalize_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(key).strip().lower()).strip("_")


class IdempotencyStore:
    """Thread-safe bounded in-memory TTL cache for idempotent transaction scoring."""

    def __init__(
        self,
        ttl_s: float = 300.0,
        max_entries: int = 10_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if ttl_s <= 0.0:
            raise ValueError(f"ttl_s must be positive; got {ttl_s}.")
        if max_entries < 1:
            raise ValueError(f"max_entries must be >= 1; got {max_entries}.")
        self.ttl_s = float(ttl_s)
        self.max_entries = int(max_entries)
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()

    def _evict_expired_locked(self, now: float) -> None:
        expired_keys = [
            key for key, (expires_at, _) in self._entries.items() if now >= expires_at
        ]
        for key in expired_keys:
            self._entries.pop(key, None)

    def get(self, transaction_id: str) -> dict[str, Any] | None:
        """Return cached decision payload with ``idempotent_replay=True`` if unexpired."""
        now = self._clock()
        with self._lock:
            entry = self._entries.get(transaction_id)
            if entry is None:
                return None
            expires_at, payload = entry
            if now >= expires_at:
                self._entries.pop(transaction_id, None)
                return None
            replay = copy.deepcopy(payload)

        replay["idempotent_replay"] = True
        if "results" in replay and isinstance(replay["results"], list):
            for item in replay["results"]:
                if isinstance(item, dict):
                    item["idempotent_replay"] = True
        return replay

    def put(self, transaction_id: str, response_payload: dict[str, Any]) -> None:
        """Store a JSON-compatible decision payload under ``transaction_id`` with TTL."""
        now = self._clock()
        stored = copy.deepcopy(response_payload)
        with self._lock:
            self._evict_expired_locked(now)
            if transaction_id in self._entries:
                self._entries.pop(transaction_id, None)
            while len(self._entries) >= self.max_entries:
                self._entries.popitem(last=False)
            self._entries[transaction_id] = (now + self.ttl_s, stored)

    def __len__(self) -> int:
        now = self._clock()
        with self._lock:
            self._evict_expired_locked(now)
            return len(self._entries)


@dataclass
class LoadedTwoStageBundle:
    """In-memory Two-Stage artifacts ready for low-latency scoring."""

    robust_scaler: RobustScaler
    stage1_clf: Any
    stage2_qsvm: Stage2QuantumSVM
    qsvm_scorer: Callable[[np.ndarray], tuple[float, float]]
    tuned_threshold: float
    low_band: float
    high_band: float
    timeout_s: float
    reduction: str
    feature_names: list[str]
    ref_medians: np.ndarray
    ref_iqrs: np.ndarray
    top_mi_indices: list[int]
    circuit_breaker: CircuitBreaker = field(
        default_factory=lambda: CircuitBreaker(failure_threshold=3, cooldown_s=30.0)
    )
    stage1_model: str = "logreg"
    stage1_models: dict[str, Any] = field(default_factory=dict)
    w_lr: float = 0.5
    w_xgb: float = 0.5


class NonBlockingShadowAuditor:
    """Asynchronous background writer appending shadow predictions to JSONL without blocking."""

    def __init__(self, audit_path: Path = DEFAULT_SHADOW_AUDIT_PATH) -> None:
        self.audit_path = Path(audit_path)
        self._queue: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._stop_event = threading.Event()
        self._worker = threading.Thread(
            target=self._writer_loop,
            name="shadow-audit-writer",
            daemon=True,
        )
        self._worker.start()

    def _writer_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue

            if item is None:
                self._queue.task_done()
                break

            batch_lines = [json.dumps(item, sort_keys=False) + "\n"]
            # Drain any immediately queued items in a single file append burst.
            while True:
                try:
                    nxt = self._queue.get_nowait()
                except queue.Empty:
                    break
                if nxt is None:
                    self._stop_event.set()
                    self._queue.task_done()
                    break
                batch_lines.append(json.dumps(nxt, sort_keys=False) + "\n")
                self._queue.task_done()

            try:
                self.audit_path.parent.mkdir(parents=True, exist_ok=True)
                with self.audit_path.open("a", encoding="utf-8") as fh:
                    fh.writelines(batch_lines)
                    fh.flush()
            except Exception as exc:  # noqa: BLE001
                logger.error("Failed writing shadow audit batch to %s: %s", self.audit_path, exc)
            finally:
                self._queue.task_done()

    def enqueue(self, record: dict[str, Any]) -> None:
        """Enqueue a shadow prediction record in O(1) without blocking request threads."""
        self._queue.put_nowait(record)

    def flush(self, timeout_s: float = 5.0) -> None:
        """Wait until all currently queued audit records are flushed to disk."""
        deadline = threading.Event()
        done_thread = threading.Thread(target=self._queue.join, daemon=True)
        done_thread.start()
        done_thread.join(timeout=timeout_s)
        _ = deadline

    def close(self) -> None:
        """Flush pending records and stop the background writer thread."""
        if not self._stop_event.is_set():
            self._queue.put_nowait(None)
            self._worker.join(timeout=3.0)
            self._stop_event.set()


def train_and_save_two_stage_artifacts(
    artifact_path: Path = DEFAULT_ARTIFACT_PATH,
    data_path: Path = DEFAULT_DATA_PATH,
    train_samples: int = 350,
    n_layers: int = 2,
    reduction: str = "pca",
    kernel_mode: str = "statevector",
    device_name: str = "lightning.qubit",
    low_band: float = 0.20,
    high_band: float = 0.80,
    timeout_s: float = 2.0,
    fn_cost: float = 10.0,
    fp_cost: float = 1.0,
    stage1_model: str = "logreg",
    w_lr: float = 0.5,
    w_xgb: float = 0.5,
    random_state: int = RANDOM_STATE,
) -> Path:
    """Train leak-free Two-Stage artifacts and persist cached Stage-2 statevectors."""
    if stage1_model not in VALID_STAGE1_MODELS:
        raise ValueError(
            f"Unsupported stage1_model={stage1_model!r}; expected one of {VALID_STAGE1_MODELS}."
        )
    X, y, _ = load_fraud_dataset(data_path=data_path, random_state=random_state)
    feature_names = list(X.columns)
    X_train_scaled, _, y_train_full, _, robust_scaler = prepare_stratified_splits(
        X, y, test_size=0.2, random_state=random_state
    )
    min_train_pos = max(4, int(round(0.06 * train_samples)))
    X_train_sub, y_train_sub = select_stratified_subset(
        X_train_scaled,
        y_train_full,
        n_samples=train_samples,
        min_positives=min_train_pos,
        random_state=random_state,
    )

    _, _, state_qnode, quantum_kernel = build_quantum_kernel_components(
        n_qubits=N_QUBITS,
        n_layers=n_layers,
        device_name=device_name,
    )

    oof_prob = compute_two_stage_oof_probabilities(
        X_train=X_train_sub,
        y_train=y_train_sub,
        quantum_kernel=quantum_kernel,
        state_qnode=state_qnode,
        low_band=low_band,
        high_band=high_band,
        timeout_s=timeout_s,
        kernel_mode=kernel_mode,
        reduction=reduction,
        stage1_model=stage1_model,
        w_lr=w_lr,
        w_xgb=w_xgb,
        n_splits=5,
        random_state=random_state,
    )
    tuned_threshold = tune_threshold_for_cost(
        y_train_sub,
        oof_prob,
        fn_cost=fn_cost,
        fp_cost=fp_cost,
    )

    lr_stage1 = fit_calibrated_classical_stage1(
        X_train_sub,
        y_train_sub,
        random_state=random_state,
        stage1_model="logreg",
    )
    xgb_stage1 = fit_calibrated_classical_stage1(
        X_train_sub,
        y_train_sub,
        random_state=random_state,
        stage1_model="xgboost",
    )
    soft_voting_stage1 = SoftVotingEnsemble(
        lr_estimator=lr_stage1,
        xgb_estimator=xgb_stage1,
        w_lr=w_lr,
        w_xgb=w_xgb,
    )
    stage1_models = {
        "logreg": lr_stage1,
        "xgboost": xgb_stage1,
        "soft_voting": soft_voting_stage1,
    }
    stage1_clf = stage1_models[stage1_model]
    stage2_qsvm = Stage2QuantumSVM(
        n_qubits=N_QUBITS,
        n_layers=n_layers,
        reduction=reduction,
        kernel_mode=kernel_mode,
        device_name=device_name,
        random_state=random_state,
        quantum_kernel=quantum_kernel,
        state_qnode=state_qnode,
    ).fit(X_train_sub, y_train_sub)

    mi_selector = SelectKBest(
        score_func=partial(mutual_info_classif, random_state=random_state),
        k=min(4, X_train_sub.shape[1]),
    ).fit(X_train_sub, y_train_sub)
    top_mi_indices = mi_selector.get_support(indices=True).astype(int).tolist()

    ref_medians = np.median(X_train_sub, axis=0)
    q75, q25 = np.percentile(X_train_sub, [75, 25], axis=0)
    ref_iqrs = np.maximum(q75 - q25, 1e-6)

    serializable_payload = {
        "robust_scaler": robust_scaler,
        "stage1_clf": stage1_clf,
        "stage1_model": stage1_model,
        "stage1_models": stage1_models,
        "w_lr": float(soft_voting_stage1.w_lr),
        "w_xgb": float(soft_voting_stage1.w_xgb),
        "compressor": stage2_qsvm.compressor_,
        "train_embeddings": stage2_qsvm.train_embeddings_,
        "train_statevectors": stage2_qsvm.train_statevectors_,
        "K_train": stage2_qsvm.K_train_,
        "svc": stage2_qsvm.svc_,
        "resolved_kernel_mode": stage2_qsvm.resolved_kernel_mode_,
        "pca_explained_variance": stage2_qsvm.pca_explained_variance_,
        "selected_feature_indices": stage2_qsvm.selected_feature_indices_,
        "tuned_threshold": float(tuned_threshold),
        "low_band": float(low_band),
        "high_band": float(high_band),
        "timeout_s": float(timeout_s),
        "reduction": reduction,
        "n_qubits": N_QUBITS,
        "n_layers": n_layers,
        "device_name": device_name,
        "feature_names": feature_names,
        "ref_medians": ref_medians,
        "ref_iqrs": ref_iqrs,
        "top_mi_indices": top_mi_indices,
    }

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(serializable_payload, artifact_path)
    return artifact_path


def load_two_stage_artifacts(
    artifact_path: Path = DEFAULT_ARTIFACT_PATH,
    auto_train_if_missing: bool = True,
) -> LoadedTwoStageBundle:
    """Load persisted Two-Stage model artifacts and rehydrate cached Stage-2 QSVM."""
    resolved_path = Path(artifact_path)
    if not resolved_path.is_file():
        if not auto_train_if_missing:
            raise FileNotFoundError(f"Model artifact not found at {resolved_path}")
        train_and_save_two_stage_artifacts(artifact_path=resolved_path)

    payload = joblib.load(resolved_path)
    n_qubits = int(payload["n_qubits"])
    n_layers = int(payload["n_layers"])
    device_name = str(payload["device_name"])
    reduction = str(payload["reduction"])

    _, _, state_qnode, quantum_kernel = build_quantum_kernel_components(
        n_qubits=n_qubits,
        n_layers=n_layers,
        device_name=device_name,
    )

    stage2_qsvm = Stage2QuantumSVM(
        n_qubits=n_qubits,
        n_layers=n_layers,
        reduction=reduction,
        kernel_mode=str(payload["resolved_kernel_mode"]),
        device_name=device_name,
        quantum_kernel=quantum_kernel,
        state_qnode=state_qnode,
    )
    stage2_qsvm.compressor_ = payload["compressor"]
    stage2_qsvm.train_embeddings_ = payload["train_embeddings"]
    stage2_qsvm.train_statevectors_ = payload["train_statevectors"]
    if stage2_qsvm.train_statevectors_ is not None:
        stage2_qsvm._train_statevectors_conj_T = stage2_qsvm.train_statevectors_.conj().T
        stage2_qsvm.statevector_cache_active_ = True
    stage2_qsvm.K_train_ = payload["K_train"]
    stage2_qsvm.svc_ = payload["svc"]
    stage2_qsvm.resolved_kernel_mode_ = str(payload["resolved_kernel_mode"])
    stage2_qsvm.pca_explained_variance_ = payload["pca_explained_variance"]
    stage2_qsvm.selected_feature_indices_ = payload["selected_feature_indices"]
    stage2_qsvm.train_gram_computations_ = 1

    def _qsvm_scorer(x_row: np.ndarray) -> tuple[float, float]:
        x_2d = np.asarray(x_row, dtype=float).reshape(1, -1)
        probs, margins = stage2_qsvm.predict_proba_and_margin(x_2d)
        return float(probs[0]), float(margins[0])

    loaded_stage1_model = str(payload.get("stage1_model", "logreg"))
    loaded_stage1_models = dict(payload.get("stage1_models", {}))
    if loaded_stage1_model not in loaded_stage1_models:
        loaded_stage1_models[loaded_stage1_model] = payload["stage1_clf"]

    return LoadedTwoStageBundle(
        robust_scaler=payload["robust_scaler"],
        stage1_clf=payload["stage1_clf"],
        stage2_qsvm=stage2_qsvm,
        qsvm_scorer=_qsvm_scorer,
        tuned_threshold=float(payload["tuned_threshold"]),
        low_band=float(payload["low_band"]),
        high_band=float(payload["high_band"]),
        timeout_s=float(payload["timeout_s"]),
        reduction=reduction,
        feature_names=list(payload["feature_names"]),
        ref_medians=np.asarray(payload["ref_medians"], dtype=float),
        ref_iqrs=np.asarray(payload["ref_iqrs"], dtype=float),
        top_mi_indices=list(payload["top_mi_indices"]),
        stage1_model=loaded_stage1_model,
        stage1_models=loaded_stage1_models,
        w_lr=float(payload.get("w_lr", 0.5)),
        w_xgb=float(payload.get("w_xgb", 0.5)),
    )


DEFAULT_EXAMPLE_FEATURES: list[float] = [
    406.0,
    -2.3122,
    1.9520,
    -1.6099,
    3.9979,
    -0.5222,
    -1.4265,
    -2.5374,
    1.3917,
    -2.7701,
    -2.7723,
    3.2020,
    -2.8999,
    -0.5952,
    -4.2893,
    0.3897,
    -1.1407,
    -2.8301,
    -0.0168,
    0.4169,
    0.1269,
    0.5172,
    -0.0350,
    -0.4652,
    0.3202,
    0.0445,
    0.1778,
    0.2611,
    -0.1433,
    0.00,
]


def _validate_numeric_scalar(value: Any, label: str) -> float:
    """Validate that ``value`` is a finite real number (rejecting bool, None, NaN, Inf)."""
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{label} must be a finite number; got {value!r}.")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be numeric; got {value!r}.") from exc
    if not math.isfinite(num):
        raise ValueError(f"{label} must be finite (NaN/Inf rejected); got {value!r}.")
    return num


def _scan_for_pii_and_nonfinite(node: Any, path: str = "body") -> None:
    """Recursively reject forbidden card/PII keys and NaN/Inf floats before scoring."""
    if isinstance(node, float) and not math.isfinite(node):
        raise ValueError(f"Non-finite float (NaN/Inf) at '{path}' is not allowed.")
    if isinstance(node, dict):
        for raw_k, val in node.items():
            key_str = str(raw_k)
            norm_k = _normalize_key(key_str)
            if norm_k in FORBIDDEN_PII_KEYS:
                raise ValueError(
                    f"Forbidden raw card/PII key '{key_str}' rejected by PII guard before scoring/logging."
                )
            _scan_for_pii_and_nonfinite(val, path=f"{path}.{key_str}")
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            _scan_for_pii_and_nonfinite(item, path=f"{path}[{idx}]")


def _validate_feature_payload_structure(
    feature_obj: Any,
    pre_scaled: bool | None,
    expected_len: int = 30,
) -> None:
    """Strictly validate feature vector length, finiteness, keys, and non-negative Amount."""
    enforce_raw_amount = pre_scaled is not True

    def _check_dict_tx(tx_dict: dict[str, Any], label: str) -> None:
        if len(tx_dict) == 0:
            raise ValueError(f"{label} feature dictionary cannot be empty.")
        for raw_k, raw_v in tx_dict.items():
            key_str = str(raw_k)
            norm_k = _normalize_key(key_str)
            if norm_k in FORBIDDEN_PII_KEYS:
                raise ValueError(
                    f"Forbidden raw card/PII key '{key_str}' rejected by PII guard."
                )
            if key_str.strip().lower() not in CANONICAL_FEATURE_KEYS_LOWER:
                raise ValueError(
                    f"Unrecognized feature key '{key_str}'. Expected credit-card features "
                    f"[Time, V1..V28, Amount]."
                )
            num_val = _validate_numeric_scalar(raw_v, f"{label}.{key_str}")
            if enforce_raw_amount and key_str.strip().lower() == "amount" and num_val < 0.0:
                raise ValueError(
                    f"Transaction Amount cannot be negative; got {num_val}."
                )

    def _check_vec_tx(tx_vec: list[Any], label: str) -> None:
        if len(tx_vec) != expected_len:
            raise ValueError(
                f"{label} must contain exactly {expected_len} features "
                f"([Time, V1..V28, Amount]); got length {len(tx_vec)}."
            )
        parsed = [
            _validate_numeric_scalar(v, f"{label}[{i}]") for i, v in enumerate(tx_vec)
        ]
        if enforce_raw_amount and parsed[-1] < 0.0:
            raise ValueError(
                f"Transaction Amount (index {expected_len - 1}) cannot be negative; "
                f"got {parsed[-1]}."
            )

    if isinstance(feature_obj, dict):
        _check_dict_tx(feature_obj, "transaction")
        return

    if isinstance(feature_obj, list):
        if len(feature_obj) == 0:
            raise ValueError("Feature list cannot be empty.")
        first = feature_obj[0]
        if isinstance(first, dict):
            for idx, item in enumerate(feature_obj):
                if not isinstance(item, dict):
                    raise ValueError(f"Mixed batch types at index {idx}; expected dict.")
                _check_dict_tx(item, f"transactions[{idx}]")
            return
        if isinstance(first, list):
            for idx, item in enumerate(feature_obj):
                if not isinstance(item, list):
                    raise ValueError(f"Mixed batch types at index {idx}; expected list.")
                _check_vec_tx(item, f"transactions[{idx}]")
            return
        _check_vec_tx(feature_obj, "features")
        return

    raise ValueError("Transaction features must be a 30-float list, feature dict, or batch list.")


class ScoreRequest(BaseModel):
    """Strict, PII-guarded single-transaction or batch scoring request payload."""

    model_config = ConfigDict(
        extra="allow",
        json_schema_extra={
            "examples": [
                {
                    "transaction_id": "tx-2026-0001",
                    "features": DEFAULT_EXAMPLE_FEATURES,
                    "shadow_mode": False,
                },
                {
                    "transaction_id": "tx-2026-0002",
                    "features": {
                        "Time": 406.0,
                        "V10": -2.7723,
                        "V12": -2.8999,
                        "V14": -4.2893,
                        "V17": -2.8301,
                        "Amount": 149.62,
                    },
                    "shadow_mode": True,
                },
            ]
        },
    )

    transaction_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=256,
        description="Optional idempotency key cached for ttl_s=300s to deduplicate retries.",
    )
    features: (
        list[float]
        | list[list[float]]
        | dict[str, float]
        | list[dict[str, float]]
        | None
    ) = Field(
        default=None,
        description=(
            "Single transaction (30 floats [Time, V1..V28, Amount] or full/partial feature dict) "
            "or a 2D batch of transactions."
        ),
    )
    transaction: list[float] | dict[str, float] | None = Field(
        default=None,
        description="Alias for a single transaction vector or feature dictionary.",
    )
    transactions: list[list[float]] | list[dict[str, float]] | None = Field(
        default=None,
        description="Batch of 30-float transaction vectors or feature dictionaries.",
    )
    data: Any = Field(default=None, description="Optional alias for features/transactions.")
    inputs: Any = Field(default=None, description="Optional alias for features/transactions.")
    instances: Any = Field(default=None, description="Optional alias for batch transactions.")
    pre_scaled: bool | None = Field(
        default=None,
        description="Set True if inputs are already RobustScaler-transformed; False for raw.",
    )
    shadow_mode: bool = Field(
        default=False,
        description="When True, logs predictions asynchronously to shadow_audit.jsonl without blocking.",
    )
    threshold: float | None = Field(
        default=None,
        allow_inf_nan=False,
        description="Optional decision threshold override (defaults to artifact tuned_threshold).",
    )
    low_band: float | None = Field(
        default=None,
        allow_inf_nan=False,
        description="Optional Stage-2 escalation lower probability bound (default: 0.20).",
    )
    high_band: float | None = Field(
        default=None,
        allow_inf_nan=False,
        description="Optional Stage-2 escalation upper probability bound (default: 0.80).",
    )
    timeout_s: float | None = Field(
        default=None,
        allow_inf_nan=False,
        description="Optional Stage-2 QSVM timeout in seconds (default: 2.0).",
    )
    stage1_model: str | None = Field(
        default=None,
        description="Optional Stage-1 pre-filter override: 'logreg', 'xgboost', or 'soft_voting'.",
    )

    @model_validator(mode="before")
    @classmethod
    def validate_pii_finiteness_and_features(cls, raw_data: Any) -> Any:
        if not isinstance(raw_data, dict):
            return raw_data

        # 1. Reject any forbidden card/PII keys or NaN/Inf anywhere in payload immediately.
        _scan_for_pii_and_nonfinite(raw_data, path="body")

        tx_id = raw_data.get("transaction_id")
        if tx_id is not None:
            if not isinstance(tx_id, str) or len(tx_id.strip()) == 0:
                raise ValueError("transaction_id must be a non-empty string when provided.")

        # Validate optional scalar tuning fields against NaN/Inf strings as well.
        for opt_num_key in ("threshold", "low_band", "high_band", "timeout_s"):
            if raw_data.get(opt_num_key) is not None:
                _validate_numeric_scalar(raw_data[opt_num_key], opt_num_key)

        pre_scaled_flag = raw_data.get("pre_scaled")
        if pre_scaled_flag is not None and not isinstance(pre_scaled_flag, bool):
            raise ValueError("pre_scaled must be a boolean when provided.")

        req_stage1 = raw_data.get("stage1_model")
        if req_stage1 is not None:
            if not isinstance(req_stage1, str) or req_stage1 not in VALID_STAGE1_MODELS:
                raise ValueError(
                    f"Invalid stage1_model={req_stage1!r}; expected one of {VALID_STAGE1_MODELS}."
                )

        # 2. Check top-level extra keys: reject unrecognized non-feature fields.
        top_feature_dict: dict[str, Any] = {}
        for k, v in raw_data.items():
            k_str = str(k)
            if k_str in DECLARED_REQUEST_KEYS:
                continue
            if k_str.strip().lower() in CANONICAL_FEATURE_KEYS_LOWER:
                top_feature_dict[k_str] = v
            else:
                raise ValueError(
                    f"Unexpected request field '{k_str}'. Raw PII and unknown fields are rejected."
                )

        # 3. Locate active feature payload and enforce non-empty, exact 30-feature length,
        # finite numeric values, and non-negative raw Amount.
        primary_candidates = [
            raw_data.get("transactions"),
            raw_data.get("instances"),
            raw_data.get("transaction"),
            raw_data.get("features"),
            raw_data.get("inputs"),
            raw_data.get("data"),
            *(
                raw_data.get(alias)
                for alias in ("sample", "samples", "input", "records", "x", "values")
            ),
        ]
        chosen_payload = next((item for item in primary_candidates if item is not None), None)
        if chosen_payload is None:
            if top_feature_dict:
                chosen_payload = top_feature_dict
            else:
                raise ValueError(
                    "Missing transaction features. Provide 'features' (30 floats or feature dict) "
                    "or 'transactions' (batch)."
                )

        _validate_feature_payload_structure(
            chosen_payload,
            pre_scaled=pre_scaled_flag,
            expected_len=len(DEFAULT_CREDITCARD_FEATURE_NAMES),
        )
        return raw_data


class SingleScoreResponse(BaseModel):
    """Scoring output contract for a single transaction."""

    prediction: int
    fraud_prob: float
    stage_used: str
    fallback_used: bool
    latency_ms: float
    reason_codes: list[str]
    circuit_state: str
    idempotent_replay: bool = False


class BatchScoreResponse(BaseModel):
    """Scoring output contract for a batch of transactions."""

    results: list[SingleScoreResponse]
    count: int
    escalation_rate: float
    fallback_count: int
    p95_latency_ms: float
    circuit_state: str
    idempotent_replay: bool = False


def _coerce_input_matrix(
    req: ScoreRequest,
    bundle: LoadedTwoStageBundle,
) -> tuple[np.ndarray, bool]:
    """Parse single or batch payload into a 2D scaled array and ``is_batch`` flag."""
    n_expected = len(bundle.feature_names)
    canonical_lookup = {name.lower(): idx for idx, name in enumerate(bundle.feature_names)}

    # Raw training medians from RobustScaler.center_ (fallback 0.0) for partial named dicts.
    raw_defaults = (
        np.asarray(bundle.robust_scaler.center_, dtype=float)
        if hasattr(bundle.robust_scaler, "center_") and bundle.robust_scaler.center_ is not None
        else np.zeros(n_expected, dtype=float)
    )
    scaled_defaults = np.asarray(bundle.ref_medians, dtype=float)

    raw_input: Any = None
    is_batch = False
    has_dict_input = False

    extra_fields = dict(req.model_extra or {})
    alias_payload = None
    for alias_key in ("sample", "samples", "input", "records", "x", "values"):
        if alias_key in extra_fields and extra_fields[alias_key] is not None:
            alias_payload = extra_fields.pop(alias_key)
            break

    if req.transactions is not None:
        raw_input = req.transactions
        is_batch = True
    elif req.instances is not None:
        raw_input = req.instances
        is_batch = True
    elif req.transaction is not None:
        raw_input = req.transaction
        is_batch = False
    elif req.features is not None:
        raw_input = req.features
        is_batch = (
            isinstance(req.features, list)
            and len(req.features) > 0
            and isinstance(req.features[0], (list, dict))
        )
    elif req.inputs is not None:
        raw_input = req.inputs
        is_batch = (
            isinstance(req.inputs, list)
            and len(req.inputs) > 0
            and isinstance(req.inputs[0], (list, dict))
        )
    elif req.data is not None:
        raw_input = req.data
        is_batch = (
            isinstance(req.data, list)
            and len(req.data) > 0
            and isinstance(req.data[0], (list, dict))
        )
    elif alias_payload is not None:
        raw_input = alias_payload
        is_batch = (
            isinstance(alias_payload, list)
            and len(alias_payload) > 0
            and isinstance(alias_payload[0], (list, dict))
        )
    elif extra_fields:
        # Support flat top-level feature dictionary: {"V14": -4.2, "Amount": 99.5, "shadow_mode": true}
        raw_input = extra_fields
        is_batch = False
    else:
        raise HTTPException(
            status_code=422,
            detail=(
                "Missing transaction features. Send {'features': [<30 floats>], 'shadow_mode': false} "
                "or {'features': {'V14': -4.29, 'Amount': 149.62}, 'shadow_mode': true} "
                "or {'transactions': [[<30 floats>], ...], 'shadow_mode': true}."
            ),
        )

    use_scaled_defaults = req.pre_scaled is True

    def _dict_to_vec(d: dict[str, Any]) -> list[float]:
        if not isinstance(d, dict) or len(d) == 0:
            raise HTTPException(status_code=422, detail="Feature dictionary cannot be empty.")
        defaults = scaled_defaults if use_scaled_defaults else raw_defaults
        vec = defaults.astype(float, copy=True)
        unknown_keys: list[str] = []
        matched = 0
        for key, val in d.items():
            idx = canonical_lookup.get(str(key).lower())
            if idx is None:
                unknown_keys.append(str(key))
                continue
            try:
                vec[idx] = float(val)
            except (TypeError, ValueError) as exc:
                raise HTTPException(
                    status_code=422,
                    detail=f"Feature '{key}' must be numeric; got {val!r}.",
                ) from exc
            matched += 1

        if unknown_keys or matched == 0:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Unrecognized feature key(s): {unknown_keys[:5]}. "
                    f"Allowed feature names: {bundle.feature_names}."
                ),
            )
        return vec.tolist()

    def _expand_28_to_30(mat_28: np.ndarray) -> np.ndarray:
        """Pad 28 PCA features [V1..V28] with reference median Time (col 0) and Amount (col 29)."""
        defaults = scaled_defaults if use_scaled_defaults else raw_defaults
        n_rows = mat_28.shape[0]
        time_col = np.full((n_rows, 1), defaults[0], dtype=float)
        amt_col = np.full((n_rows, 1), defaults[-1], dtype=float)
        return np.hstack([time_col, mat_28, amt_col])

    try:
        if is_batch:
            if not isinstance(raw_input, list) or len(raw_input) == 0:
                raise HTTPException(
                    status_code=422, detail="Batch transactions list cannot be empty."
                )
            if isinstance(raw_input[0], dict):
                has_dict_input = True
                rows = [_dict_to_vec(item) for item in raw_input]
            else:
                rows = raw_input
            X_mat = np.asarray(rows, dtype=float)
        else:
            if isinstance(raw_input, dict):
                has_dict_input = True
                X_mat = np.asarray([_dict_to_vec(raw_input)], dtype=float)
            else:
                X_mat = np.asarray(raw_input, dtype=float).reshape(1, -1)
    except HTTPException:
        raise
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Could not parse numeric feature array: {exc}",
        ) from exc

    if X_mat.ndim != 2 or X_mat.shape[1] != n_expected:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Expected {n_expected} features ([Time, V1..V28, Amount]) "
                f"or a named feature dict; got shape {X_mat.shape}."
            ),
        )
    if not np.all(np.isfinite(X_mat)):
        raise HTTPException(status_code=422, detail="Input features must be finite numbers.")
    if req.pre_scaled is not True and bool(np.any(X_mat[:, -1] < 0.0)):
        raise HTTPException(
            status_code=422,
            detail="Transaction Amount cannot be negative.",
        )

    if req.pre_scaled is False:
        should_scale = True
    elif req.pre_scaled is True:
        should_scale = False
    else:
        # Raw creditcard.csv transactions pass dict keys or unscaled Time (seconds >> 10).
        should_scale = has_dict_input or bool(np.any(np.abs(X_mat[:, 0]) > 50.0))

    if should_scale:
        import pandas as pd

        X_df = pd.DataFrame(X_mat, columns=bundle.feature_names)
        X_mat = bundle.robust_scaler.transform(X_df)

    return X_mat, is_batch


def _build_reason_codes(
    x_scaled: np.ndarray,
    fraud_prob: float,
    classical_prob: float,
    threshold: float,
    low_band: float,
    high_band: float,
    escalated: bool,
    fallback_used: bool,
    shadow_mode: bool,
    bundle: LoadedTwoStageBundle,
) -> list[str]:
    """Generate structured, interpretable routing and anomaly reason codes."""
    codes: list[str] = []

    if not escalated:
        if classical_prob < low_band:
            codes.append("FAST_PATH_LOW_RISK")
        else:
            codes.append("FAST_PATH_HIGH_RISK")
    elif fallback_used:
        codes.append("GRAY_ZONE_ESCALATED")
        codes.append("STAGE2_FALLBACK_TO_CLASSICAL")
    else:
        codes.append("GRAY_ZONE_QSVM_SCORED")

    if fraud_prob >= threshold:
        codes.append("ABOVE_COST_TUNED_THRESHOLD")
    else:
        codes.append("BELOW_COST_TUNED_THRESHOLD")

    # Highlight up to 2 top fraud-indicator features with strong robust z-score deviations.
    deviations: list[tuple[float, str]] = []
    for idx in bundle.top_mi_indices:
        z_iqr = abs(float(x_scaled[idx] - bundle.ref_medians[idx])) / float(bundle.ref_iqrs[idx])
        if z_iqr >= 2.5:
            fname = bundle.feature_names[idx]
            deviations.append((z_iqr, f"ANOMALOUS_{fname.upper()}"))
    deviations.sort(reverse=True)
    codes.extend(code for _, code in deviations[:2])

    if shadow_mode:
        codes.append("SHADOW_MODE_AUDIT")

    return codes


def create_app(
    artifact_path: Path | None = None,
    shadow_audit_path: Path | None = None,
    circuit_breaker: CircuitBreaker | None = None,
    idempotency_store: IdempotencyStore | None = None,
) -> FastAPI:
    """Create and configure the FastAPI scoring application."""
    resolved_artifact = Path(
        artifact_path or os.environ.get("QSVM_ARTIFACT_PATH", str(DEFAULT_ARTIFACT_PATH))
    )
    resolved_audit = Path(
        shadow_audit_path or os.environ.get("SHADOW_AUDIT_PATH", str(DEFAULT_SHADOW_AUDIT_PATH))
    )

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        loaded = load_two_stage_artifacts(resolved_artifact)
        if circuit_breaker is not None:
            loaded.circuit_breaker = circuit_breaker
        app_instance.state.bundle = loaded
        app_instance.state.shadow_auditor = NonBlockingShadowAuditor(resolved_audit)
        if app_instance.state.idempotency_store is None:
            app_instance.state.idempotency_store = idempotency_store or IdempotencyStore()
        try:
            yield
        finally:
            auditor: NonBlockingShadowAuditor | None = getattr(
                app_instance.state, "shadow_auditor", None
            )
            if auditor is not None:
                auditor.flush(timeout_s=3.0)
                auditor.close()

    app_instance = FastAPI(
        title="Unisys Challenge 07 — Two-Stage Quantum-Classical Fraud Scoring API",
        version="1.1.0",
        lifespan=lifespan,
    )
    app_instance.state.artifact_path = resolved_artifact
    app_instance.state.shadow_audit_path = resolved_audit
    app_instance.state.bundle = None
    app_instance.state.shadow_auditor = None
    app_instance.state.idempotency_store = idempotency_store

    def _get_runtime_components() -> tuple[
        LoadedTwoStageBundle, NonBlockingShadowAuditor, IdempotencyStore
    ]:
        if app_instance.state.bundle is None:
            loaded = load_two_stage_artifacts(app_instance.state.artifact_path)
            if circuit_breaker is not None:
                loaded.circuit_breaker = circuit_breaker
            app_instance.state.bundle = loaded
        if app_instance.state.shadow_auditor is None:
            app_instance.state.shadow_auditor = NonBlockingShadowAuditor(
                app_instance.state.shadow_audit_path
            )
        if app_instance.state.idempotency_store is None:
            app_instance.state.idempotency_store = IdempotencyStore()
        return (
            app_instance.state.bundle,
            app_instance.state.shadow_auditor,
            app_instance.state.idempotency_store,
        )

    def _sanitize_json_error_tree(obj: Any) -> Any:
        """Recursively sanitize non-finite floats and Exception objects for JSONResponse."""
        if isinstance(obj, float):
            return repr(obj) if not math.isfinite(obj) else obj
        if isinstance(obj, dict):
            return {str(k): _sanitize_json_error_tree(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_sanitize_json_error_tree(item) for item in obj]
        if isinstance(obj, BaseException):
            return str(obj)
        return obj

    @app_instance.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        safe_errors = _sanitize_json_error_tree(exc.errors())
        return JSONResponse(
            status_code=422,
            content={
                "detail": safe_errors,
                "expected_payload_examples": {
                    "single_vector": {
                        "features": "[30 floats: Time, V1..V28, Amount]",
                        "shadow_mode": False,
                    },
                    "single_named_dict": {
                        "features": {"Time": 406.0, "V14": -4.29, "V17": -2.83, "Amount": 149.62},
                        "shadow_mode": True,
                    },
                    "batch": {
                        "transactions": ["[30 floats]", "[30 floats]"],
                        "shadow_mode": True,
                    },
                },
            },
        )

    @app_instance.get("/health")
    def health() -> dict[str, Any]:
        bundle, _, idem_store = _get_runtime_components()
        return {
            "status": "ok",
            "reduction": bundle.reduction,
            "tuned_threshold": round(bundle.tuned_threshold, 4),
            "low_band": bundle.low_band,
            "high_band": bundle.high_band,
            "timeout_s": bundle.timeout_s,
            "n_features": len(bundle.feature_names),
            "stage1_model": bundle.stage1_model,
            "available_stage1_models": sorted(bundle.stage1_models.keys()),
            "w_lr": round(bundle.w_lr, 4),
            "w_xgb": round(bundle.w_xgb, 4),
            "circuit_state": bundle.circuit_breaker.state,
            "idempotency_cache_size": len(idem_store),
        }

    @app_instance.post(
        "/score",
        response_model=SingleScoreResponse | BatchScoreResponse,
    )
    def score_endpoint(
        payload: ScoreRequest | list[Any] = Body(
            ...,
            openapi_examples={
                "single_30_features": {
                    "summary": "Single transaction (30 features, shadow_mode=false)",
                    "value": {
                        "features": DEFAULT_EXAMPLE_FEATURES,
                        "shadow_mode": False,
                    },
                },
                "single_partial_dict_shadow": {
                    "summary": "Named feature dict (partial or full, shadow_mode=true)",
                    "value": {
                        "features": {
                            "Time": 406.0,
                            "V10": -2.7723,
                            "V12": -2.8999,
                            "V14": -4.2893,
                            "V17": -2.8301,
                            "Amount": 149.62,
                        },
                        "shadow_mode": True,
                    },
                },
                "batch_shadow": {
                    "summary": "Batch scoring with shadow_mode=true",
                    "value": {
                        "transactions": [
                            DEFAULT_EXAMPLE_FEATURES,
                            [0.0] * 30,
                        ],
                        "shadow_mode": True,
                    },
                },
            },
        ),
        shadow_mode: bool | None = Query(default=None),
    ) -> SingleScoreResponse | BatchScoreResponse:
        bundle, shadow_auditor, idem_store = _get_runtime_components()
        if isinstance(payload, list):
            try:
                _scan_for_pii_and_nonfinite(payload, path="body")
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            try:
                if len(payload) > 0 and isinstance(payload[0], (list, dict)):
                    req = ScoreRequest(transactions=payload)
                else:
                    req = ScoreRequest(features=payload)
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        else:
            req = payload

        effective_shadow = req.shadow_mode if shadow_mode is None else bool(shadow_mode)
        threshold = float(bundle.tuned_threshold if req.threshold is None else req.threshold)
        low_band = float(bundle.low_band if req.low_band is None else req.low_band)
        high_band = float(bundle.high_band if req.high_band is None else req.high_band)
        timeout_s = float(bundle.timeout_s if req.timeout_s is None else req.timeout_s)

        if not (0.0 <= low_band < high_band <= 1.0):
            raise HTTPException(
                status_code=422,
                detail=f"Expected 0.0 <= low_band < high_band <= 1.0; got [{low_band}, {high_band}].",
            )
        if timeout_s <= 0.0:
            raise HTTPException(status_code=422, detail="timeout_s must be positive.")

        X_scaled, is_batch = _coerce_input_matrix(req, bundle)

        selected_stage1_name = req.stage1_model or bundle.stage1_model
        if req.stage1_model is not None:
            if req.stage1_model not in bundle.stage1_models:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"Requested stage1_model='{req.stage1_model}' is not available in "
                        f"the loaded artifact bundle ({sorted(bundle.stage1_models.keys())}). "
                        f"Re-run 'serve_api.py --train-artifacts --stage1-model {req.stage1_model}'."
                    ),
                )
            active_stage1_clf = bundle.stage1_models[req.stage1_model]
        else:
            active_stage1_clf = bundle.stage1_clf

        tx_id = req.transaction_id.strip() if req.transaction_id is not None else None
        if tx_id:
            cached_replay = idem_store.get(tx_id)
            if cached_replay is not None:
                if "results" in cached_replay:
                    return BatchScoreResponse(**cached_replay)
                return SingleScoreResponse(**cached_replay)

        fallback_res = score_with_fallback(
            X_scaled,
            active_stage1_clf,
            bundle.qsvm_scorer,
            low_band=low_band,
            high_band=high_band,
            timeout_s=timeout_s,
            feature_names=bundle.feature_names,
            threshold=threshold,
            shadow_mode=effective_shadow,
            circuit_breaker=bundle.circuit_breaker,
        )

        now_iso = datetime.now(timezone.utc).isoformat()
        items: list[SingleScoreResponse] = []

        for i in range(len(X_scaled)):
            prob = float(fallback_res.y_prob[i])
            cls_prob = float(fallback_res.classical_prob[i])
            escalated = bool(fallback_res.escalated_mask[i])
            fb_used = bool(fallback_res.fallback_mask[i])
            lat_ms = float(fallback_res.latencies_ms[i])
            c_state = (
                fallback_res.circuit_states[i]
                if i < len(fallback_res.circuit_states)
                else fallback_res.circuit_state
            )
            raw_margin = float(fallback_res.qsvm_decision_margins[i])
            margin_opt = round(raw_margin, 6) if np.isfinite(raw_margin) else None
            pred = int(prob >= threshold)

            if not escalated:
                stage_used = "stage1_classical"
            elif fb_used:
                stage_used = "stage1_classical_fallback"
            else:
                stage_used = "stage2_qsvm"

            reasons = list(fallback_res.reason_codes[i])

            item = SingleScoreResponse(
                prediction=pred,
                fraud_prob=round(prob, 6),
                stage_used=stage_used,
                fallback_used=fb_used,
                latency_ms=round(lat_ms, 4),
                reason_codes=reasons,
                circuit_state=c_state,
                idempotent_replay=False,
            )
            items.append(item)

            if effective_shadow:
                shadow_auditor.enqueue(
                    {
                        "timestamp": now_iso,
                        "transaction_id": tx_id,
                        "shadow_mode": True,
                        "batch_index": i,
                        "prediction": item.prediction,
                        "fraud_prob": item.fraud_prob,
                        "classical_prob": round(cls_prob, 6),
                        "qsvm_decision_margin": margin_opt,
                        "threshold": round(threshold, 6),
                        "stage_used": item.stage_used,
                        "stage1_model": selected_stage1_name,
                        "fallback_used": item.fallback_used,
                        "circuit_state": item.circuit_state,
                        "latency_ms": item.latency_ms,
                        "reason_codes": item.reason_codes,
                    }
                )

        if not is_batch:
            single_resp = items[0]
            if tx_id:
                idem_store.put(tx_id, single_resp.model_dump())
            return single_resp

        batch_resp = BatchScoreResponse(
            results=items,
            count=len(items),
            escalation_rate=round(fallback_res.escalation_rate, 6),
            fallback_count=fallback_res.fallback_count,
            p95_latency_ms=round(fallback_res.p95_latency_ms, 4),
            circuit_state=fallback_res.circuit_state,
            idempotent_replay=False,
        )
        if tx_id:
            idem_store.put(tx_id, batch_resp.model_dump())
        return batch_resp

    return app_instance


app = create_app()


def run_api_smoke_test() -> None:
    """Verify POST /score single, batch, fallback, and non-blocking shadow_audit.jsonl."""
    from fastapi.testclient import TestClient

    test_audit_path = WORKSPACE_DIR / "shadow_audit.jsonl"
    prior_lines = (
        len(test_audit_path.read_text(encoding="utf-8").splitlines())
        if test_audit_path.is_file()
        else 0
    )

    X, y, _ = load_fraud_dataset(data_path=DEFAULT_DATA_PATH, random_state=RANDOM_STATE)
    _, X_te_scaled, _, y_te_full, _ = prepare_stratified_splits(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    X_te_sub, _ = select_stratified_subset(
        X_te_scaled, y_te_full, n_samples=150, min_positives=9, random_state=RANDOM_STATE + 1
    )

    test_app = create_app(shadow_audit_path=test_audit_path)
    required_keys = {
        "prediction",
        "fraud_prob",
        "stage_used",
        "fallback_used",
        "latency_ms",
        "reason_codes",
        "circuit_state",
        "idempotent_replay",
    }

    with TestClient(test_app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200, health_resp.text

        # Find a gray-zone sample on the loaded bundle so we test Stage-2 QSVM escalation too.
        bundle: LoadedTwoStageBundle = test_app.state.bundle
        p_cls_all = bundle.stage1_clf.predict_proba(X_te_sub)[:, 1]
        gray_indices = np.flatnonzero((p_cls_all >= 0.20) & (p_cls_all <= 0.80))
        fast_indices = np.flatnonzero(p_cls_all < 0.20)
        assert len(fast_indices) > 0

        # 1. Single fast-path transaction
        r_single = client.post(
            "/score",
            json={"features": X_te_sub[fast_indices[0]].tolist(), "pre_scaled": True},
        )
        assert r_single.status_code == 200, r_single.text
        body_single = r_single.json()
        assert set(body_single.keys()) == required_keys
        assert body_single["stage_used"] == "stage1_classical"
        assert body_single["fallback_used"] is False

        # 2. Single gray-zone transaction + batch with shadow_mode=True
        sample_indices = [int(fast_indices[0])]
        if len(gray_indices) > 0:
            sample_indices.append(int(gray_indices[0]))
        else:
            sample_indices.append(int(fast_indices[1]))

        r_batch = client.post(
            "/score",
            json={
                "transactions": X_te_sub[sample_indices].tolist(),
                "pre_scaled": True,
                "shadow_mode": True,
            },
        )
        assert r_batch.status_code == 200, r_batch.text
        body_batch = r_batch.json()
        assert body_batch["count"] == 2
        for item in body_batch["results"]:
            assert set(item.keys()) == required_keys
            assert "SHADOW_MODE_AUDIT" in item["reason_codes"]
        if len(gray_indices) > 0:
            assert body_batch["results"][1]["stage_used"] == "stage2_qsvm"
            assert any(
                "qsvm_decision_margin=" in code
                for code in body_batch["results"][1]["reason_codes"]
            )
        for rank_prefix in ("STAGE1_TOP1_", "STAGE1_TOP2_", "STAGE1_TOP3_"):
            assert any(
                code.startswith(rank_prefix)
                for code in body_single["reason_codes"]
            )

        # 3. Partial named feature dict + flat top-level dict + 28-feature V1..V28 + raw list
        r_partial = client.post(
            "/score",
            json={
                "features": {"Time": 406.0, "V14": -4.29, "V17": -2.83, "Amount": 149.62},
                "shadow_mode": False,
            },
        )
        assert r_partial.status_code == 200, r_partial.text
        assert set(r_partial.json().keys()) == required_keys

        r_flat = client.post(
            "/score",
            json={"V14": -8.5, "V17": -5.1, "Amount": 250.0, "shadow_mode": True},
        )
        assert r_flat.status_code == 200, r_flat.text
        assert "SHADOW_MODE_AUDIT" in r_flat.json()["reason_codes"]

        r_wrong_len = client.post(
            "/score",
            json={"features": [0.0] * 28, "shadow_mode": False},
        )
        assert r_wrong_len.status_code == 422, r_wrong_len.text

        r_raw_list = client.post(
            "/score?shadow_mode=true",
            json=DEFAULT_EXAMPLE_FEATURES,
        )
        assert r_raw_list.status_code == 200, r_raw_list.text
        assert "SHADOW_MODE_AUDIT" in r_raw_list.json()["reason_codes"]

        # 4. Simulated Stage-2 exception fallback
        if len(gray_indices) > 0:
            orig_scorer = bundle.qsvm_scorer

            def _err_scorer(_x: np.ndarray) -> float:
                raise RuntimeError("Simulated quantum hardware offline")

            bundle.qsvm_scorer = _err_scorer
            try:
                r_fb = client.post(
                    "/score",
                    json={"features": X_te_sub[int(gray_indices[0])].tolist(), "pre_scaled": True},
                )
                assert r_fb.status_code == 200, r_fb.text
                fb_json = r_fb.json()
                assert fb_json["fallback_used"] is True
                assert fb_json["stage_used"] == "stage1_classical_fallback"
            finally:
                bundle.qsvm_scorer = orig_scorer

        test_app.state.shadow_auditor.flush(timeout_s=5.0)

    assert test_audit_path.is_file(), "Expected shadow_audit.jsonl to be created"
    lines = test_audit_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) >= prior_lines + 2, (
        f"Expected at least 2 new shadow audit lines; had {prior_lines}, now {len(lines)}"
    )
    last_record = json.loads(lines[-1])
    assert last_record["shadow_mode"] is True
    assert "fraud_prob" in last_record and "stage_used" in last_record


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve Two-Stage Fraud Scoring FastAPI endpoint.")
    parser.add_argument("--smoke-test", action="store_true", help="Run FastAPI endpoint smoke checks.")
    parser.add_argument("--train-artifacts", action="store_true", help="Pre-train and save model artifacts.")
    parser.add_argument("--stage1-model", choices=list(VALID_STAGE1_MODELS), default="logreg")
    parser.add_argument("--w-lr", type=float, default=0.5)
    parser.add_argument("--w-xgb", type=float, default=0.5)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.train_artifacts:
        saved = train_and_save_two_stage_artifacts(
            DEFAULT_ARTIFACT_PATH,
            stage1_model=args.stage1_model,
            w_lr=args.w_lr,
            w_xgb=args.w_xgb,
        )
        print(
            f"Saved Two-Stage artifacts : {saved} "
            f"(default stage1_model={args.stage1_model}, w_lr={args.w_lr}, w_xgb={args.w_xgb})"
        )
        return

    if args.smoke_test:
        run_api_smoke_test()
        print(
            "Serve API smoke checks : PASSED "
            "(POST /score single & batch, Stage-2 escalation, fallback, non-blocking shadow_audit.jsonl)"
        )
        return

    uvicorn.run("serve_api:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
