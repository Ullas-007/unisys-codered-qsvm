"""Field deployment guardrails for the Two-Stage (Classical + QSVM) fraud pipeline.

Implements two production safeguards for hybrid quantum-classical fraud scoring:
  1. ``tune_threshold_for_cost``: Selects an asymmetric-cost optimal decision
     threshold minimizing ``fn_cost * FN + fp_cost * FP`` from stratified
     out-of-fold (OOF) validation probabilities on the training split (avoiding
     in-sample overfitting on small quantum benchmark sample counts).
  2. ``score_with_fallback``: Wraps Stage-2 QSVM inference behind a configurable
     gray-zone probability band (``[0.20, 0.80]`` by default), enforces a strict
     per-transaction timeout guard (``timeout_s=2.0``), tracks per-sample
     latency (``p95_latency_ms``), and automatically falls back to the calibrated
     Stage-1 classical probability upon timeout or exception.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
import logging
from pathlib import Path
import threading
import time
from typing import Any, Callable
import warnings

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from xgboost import XGBClassifier

from data_and_baselines import (
    DEFAULT_DATA_PATH,
    RANDOM_STATE,
    EvaluationResult,
    evaluate_model,
    load_fraud_dataset,
    prepare_stratified_splits,
)
from qsvm_fraud import (
    N_QUBITS,
    VALID_REDUCTION_MODES,
    QuantumBackendConfig,
    Stage2QuantumSVM,
    build_dispute_reason_codes,
    build_quantum_kernel_components,
    extract_stage1_linear_coef,
    select_stratified_subset,
)

logger = logging.getLogger("field_guardrails")

VALID_STAGE1_MODELS = ("logreg", "xgboost", "soft_voting")

DEFAULT_TIER_LOW_THRESHOLD = 0.20
DEFAULT_TIER_HIGH_THRESHOLD = 0.80
TIER_APPROVE = "APPROVE"
TIER_REVIEW = "REVIEW"
TIER_BLOCK = "BLOCK"
TIER_ACTION_MAP: dict[str, str] = {
    TIER_APPROVE: "ALLOW",
    TIER_REVIEW: "STEP_UP_OR_REVIEW",
    TIER_BLOCK: "DENY",
}
TIER_REASON_CODE_MAP: dict[str, str] = {
    TIER_APPROVE: "TIER_APPROVE",
    TIER_REVIEW: "TIER_REVIEW_STEP_UP",
    TIER_BLOCK: "TIER_BLOCK",
}


def classify_decision_tier(
    prob: float,
    tier_low_threshold: float = DEFAULT_TIER_LOW_THRESHOLD,
    tier_high_threshold: float = DEFAULT_TIER_HIGH_THRESHOLD,
) -> tuple[str, str, str]:
    """Map a fraud probability into ``(decision_tier, recommended_action, reason_code)``.

    Mapping:
      - ``p < tier_low_threshold``  -> ``("APPROVE", "ALLOW", "TIER_APPROVE")``
      - ``tier_low <= p < tier_high`` -> ``("REVIEW", "STEP_UP_OR_REVIEW", "TIER_REVIEW_STEP_UP")``
      - ``p >= tier_high_threshold`` -> ``("BLOCK", "DENY", "TIER_BLOCK")``
    """
    if not (0.0 <= tier_low_threshold < tier_high_threshold <= 1.0):
        raise ValueError(
            f"Expected 0.0 <= tier_low_threshold < tier_high_threshold <= 1.0; "
            f"got [{tier_low_threshold}, {tier_high_threshold}]."
        )
    p_val = float(prob)
    if not np.isfinite(p_val):
        raise ValueError(f"Probability must be finite; got {prob!r}.")
    p_clipped = float(np.clip(p_val, 0.0, 1.0))

    if p_clipped < tier_low_threshold:
        tier = TIER_APPROVE
    elif p_clipped < tier_high_threshold:
        tier = TIER_REVIEW
    else:
        tier = TIER_BLOCK
    return tier, TIER_ACTION_MAP[tier], TIER_REASON_CODE_MAP[tier]


class CircuitBreaker:
    """Thread-safe Half-Open Circuit Breaker guarding Stage-2 QSVM inference.

    States:
      - ``CLOSED``: Normal operation; gray-zone transactions route to Stage-2 QSVM.
        After ``failure_threshold`` consecutive timeouts/exceptions, trips to ``OPEN``.
      - ``OPEN``: Fast-fails gray-zone transactions directly to Stage-1 classical
        fallback without invoking Stage-2 QSVM or waiting for ``timeout_s``.
        Transitions to ``HALF_OPEN`` once ``cooldown_s`` has elapsed.
      - ``HALF_OPEN``: Allows exactly 1 probe transaction through to Stage-2 QSVM.
        On probe success, resets to ``CLOSED``; on probe failure, re-opens for
        another ``cooldown_s`` window.
    """

    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"

    def __init__(
        self,
        failure_threshold: int = 3,
        cooldown_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError(f"failure_threshold must be >= 1; got {failure_threshold}.")
        if cooldown_s <= 0.0:
            raise ValueError(f"cooldown_s must be positive; got {cooldown_s}.")
        self.failure_threshold = int(failure_threshold)
        self.cooldown_s = float(cooldown_s)
        self._clock = clock
        self._lock = threading.RLock()
        self._state: str = self.CLOSED
        self._consecutive_failures: int = 0
        self._opened_at: float | None = None
        self._half_open_probe_in_flight: bool = False
        self.transitions: list[tuple[str, str, str]] = []

    def _transition(self, new_state: str, reason: str) -> None:
        prev_state = self._state
        if prev_state == new_state:
            return
        self._state = new_state
        self.transitions.append((prev_state, new_state, reason))
        log_fn = logger.warning if new_state == self.OPEN else logger.info
        log_fn(
            "CircuitBreaker state transition: %s -> %s (%s)",
            prev_state,
            new_state,
            reason,
        )

    def _refresh_cooldown_locked(self) -> None:
        if self._state == self.OPEN and self._opened_at is not None:
            elapsed = self._clock() - self._opened_at
            if elapsed >= self.cooldown_s:
                self._half_open_probe_in_flight = False
                self._transition(
                    self.HALF_OPEN,
                    f"cooldown {elapsed:.2f}s >= {self.cooldown_s:.2f}s elapsed",
                )

    @property
    def state(self) -> str:
        """Current circuit state (checking whether an OPEN cooldown has expired)."""
        with self._lock:
            self._refresh_cooldown_locked()
            return self._state

    @property
    def consecutive_failures(self) -> int:
        """Current count of consecutive Stage-2 failures."""
        with self._lock:
            return self._consecutive_failures

    def allow_request(self) -> tuple[bool, str]:
        """Determine whether a gray-zone transaction may call Stage-2 QSVM.

        Returns ``(allowed, current_state)``. In ``HALF_OPEN``, only 1 probe
        request is permitted through at a time.
        """
        with self._lock:
            self._refresh_cooldown_locked()
            if self._state == self.CLOSED:
                return True, self.CLOSED
            if self._state == self.OPEN:
                return False, self.OPEN
            # HALF_OPEN: allow exactly 1 probe transaction through.
            if not self._half_open_probe_in_flight:
                self._half_open_probe_in_flight = True
                return True, self.HALF_OPEN
            return False, self.HALF_OPEN

    def record_success(self) -> str:
        """Record a successful Stage-2 QSVM call, resetting HALF_OPEN -> CLOSED."""
        with self._lock:
            self._consecutive_failures = 0
            self._half_open_probe_in_flight = False
            self._opened_at = None
            if self._state != self.CLOSED:
                self._transition(self.CLOSED, "Stage-2 QSVM probe succeeded")
            return self._state

    def record_failure(self, reason: str = "Stage-2 failure") -> str:
        """Record a Stage-2 timeout or exception, tripping or re-opening the circuit."""
        with self._lock:
            self._half_open_probe_in_flight = False
            if self._state == self.HALF_OPEN:
                self._consecutive_failures = max(
                    self._consecutive_failures + 1, self.failure_threshold
                )
                self._opened_at = self._clock()
                self._transition(
                    self.OPEN,
                    f"HALF_OPEN probe failed ({reason}); re-opening for {self.cooldown_s:.1f}s",
                )
                return self._state

            self._consecutive_failures += 1
            if self._state == self.CLOSED and self._consecutive_failures >= self.failure_threshold:
                self._opened_at = self._clock()
                self._transition(
                    self.OPEN,
                    f"{self._consecutive_failures} consecutive failures ({reason}); "
                    f"cooldown={self.cooldown_s:.1f}s",
                )
            return self._state


@dataclass(frozen=True)
class FallbackScoreResult:
    """Outputs and operational telemetry from gray-zone QSVM scoring with fallback."""

    y_prob: np.ndarray
    classical_prob: np.ndarray
    escalated_mask: np.ndarray
    fallback_mask: np.ndarray
    latencies_ms: np.ndarray
    escalated_count: int
    escalation_rate: float
    fallback_count: int
    p95_latency_ms: float
    low_band: float
    high_band: float
    timeout_s: float
    fallback_reasons: list[str]
    reason_codes: list[list[str]] = field(default_factory=list)
    qsvm_decision_margins: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=float)
    )
    circuit_states: list[str] = field(default_factory=list)
    circuit_state: str = CircuitBreaker.CLOSED
    decision_tiers: list[str] = field(default_factory=list)
    recommended_actions: list[str] = field(default_factory=list)
    tier_low_threshold: float = DEFAULT_TIER_LOW_THRESHOLD
    tier_high_threshold: float = DEFAULT_TIER_HIGH_THRESHOLD


@dataclass(frozen=True)
class GuardrailBenchmarkResult:
    """End-to-end cost-tuning and fallback guardrail metrics on a train/test split."""

    tuned_threshold: float
    fn_cost: float
    fp_cost: float
    oof_prob: np.ndarray
    oof_default_cost: float
    oof_tuned_cost: float
    escalation_rate: float
    escalated_count: int
    test_count: int
    fallback_count: int
    p95_latency_ms: float
    low_band: float
    high_band: float
    timeout_s: float
    default_metrics: EvaluationResult
    tuned_metrics: EvaluationResult
    default_cost: float
    tuned_cost: float
    runtime_s: float
    scoring: FallbackScoreResult
    stage1_model: str = "logreg"
    w_lr: float = 0.5
    w_xgb: float = 0.5


def compute_expected_cost(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    fn_cost: float = 10.0,
    fp_cost: float = 1.0,
) -> float:
    """Compute asymmetric misclassification cost ``fn_cost * FN + fp_cost * FP``."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    fn = int(np.sum((y_pred_arr == 0) & (y_true_arr == 1)))
    fp = int(np.sum((y_pred_arr == 1) & (y_true_arr == 0)))
    return float(fn_cost * fn + fp_cost * fp)


def tune_threshold_for_cost(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fn_cost: float = 10.0,
    fp_cost: float = 1.0,
) -> float:
    """Pick the decision threshold minimizing ``fn_cost * FN + fp_cost * FP``.

    Expects ``y_prob`` to be stratified out-of-fold validation probabilities
    computed on the training split so threshold tuning does not overfit
    in-sample scores on small sample counts.

    Among thresholds achieving the minimum total OOF cost, ties are broken by
    highest F1 score, then highest recall, and finally the midpoint (maximum
    decision margin) of the winning contiguous threshold plateau.
    """
    y_true_arr = np.asarray(y_true, dtype=int).ravel()
    y_prob_arr = np.asarray(y_prob, dtype=float).ravel()

    if y_true_arr.shape[0] == 0 or y_true_arr.shape != y_prob_arr.shape:
        raise ValueError(
            f"y_true and y_prob must be non-empty 1D arrays of equal length; "
            f"got {y_true_arr.shape} vs {y_prob_arr.shape}."
        )
    if not np.all(np.isfinite(y_prob_arr)):
        raise ValueError("y_prob contains non-finite values.")
    if fn_cost < 0.0 or fp_cost < 0.0:
        raise ValueError(f"Costs must be non-negative; got fn_cost={fn_cost}, fp_cost={fp_cost}.")
    if not np.all(np.isin(y_true_arr, [0, 1])):
        raise ValueError("y_true must contain binary labels in {0, 1}.")

    probs = np.clip(y_prob_arr, 0.0, 1.0)
    unique_p = np.unique(probs)
    midpoints = (
        0.5 * (unique_p[:-1] + unique_p[1:])
        if len(unique_p) > 1
        else np.array([0.5], dtype=float)
    )
    grid = np.linspace(0.01, 0.99, 981)
    boundary_candidates = np.array(
        [
            max(1e-4, 0.5 * float(unique_p[0])),
            min(1.0 - 1e-4, 0.5 * (float(unique_p[-1]) + 1.0)),
            0.50,
        ],
        dtype=float,
    )

    candidates = np.unique(
        np.clip(np.concatenate([midpoints, grid, boundary_candidates]), 1e-4, 1.0 - 1e-4)
    )

    preds = probs[:, None] >= candidates[None, :]
    pos_mask = (y_true_arr == 1)[:, None]
    neg_mask = ~pos_mask

    tp = np.sum(preds & pos_mask, axis=0)
    fp = np.sum(preds & neg_mask, axis=0)
    fn = np.sum((~preds) & pos_mask, axis=0)
    costs = fn_cost * fn + fp_cost * fp

    min_cost = float(np.min(costs))
    tied_idx = np.flatnonzero(np.isclose(costs, min_cost, atol=1e-9))

    denom = np.maximum(2 * tp[tied_idx] + fp[tied_idx] + fn[tied_idx], 1)
    f1_tied = (2.0 * tp[tied_idx]) / denom
    best_f1 = float(np.max(f1_tied))
    tied_idx = tied_idx[np.isclose(f1_tied, best_f1, atol=1e-9)]

    best_tp = int(np.max(tp[tied_idx]))
    tied_idx = tied_idx[tp[tied_idx] == best_tp]

    # Split into contiguous index runs in case multiple plateaus tie identically,
    # then choose the widest margin plateau (tie-breaking closest to 0.50).
    splits = np.where(np.diff(tied_idx) > 1)[0] + 1
    runs = np.split(tied_idx, splits)
    best_run = max(
        runs,
        key=lambda run: (
            float(candidates[run[-1]] - candidates[run[0]]),
            -abs(0.5 * float(candidates[run[0]] + candidates[run[-1]]) - 0.50),
        ),
    )
    tuned_threshold = 0.5 * float(candidates[best_run[0]] + candidates[best_run[-1]])
    return float(np.clip(tuned_threshold, 1e-4, 1.0 - 1e-4))


class SoftVotingEnsemble:
    """Calibrated Soft Voting ensemble combining Logistic Regression and XGBoost.

    Computes ``P_ensemble = w_lr * P_lr + w_xgb * P_xgb`` (normalized if weights
    do not sum to 1.0) using pre-fitted, leak-free calibrated base estimators.
    """

    def __init__(
        self,
        lr_estimator: Any,
        xgb_estimator: Any,
        w_lr: float = 0.5,
        w_xgb: float = 0.5,
    ) -> None:
        if w_lr < 0.0 or w_xgb < 0.0 or (w_lr + w_xgb) <= 0.0:
            raise ValueError(
                f"Soft voting weights must be non-negative with positive sum; "
                f"got w_lr={w_lr}, w_xgb={w_xgb}."
            )
        weight_sum = float(w_lr + w_xgb)
        self.lr_estimator = lr_estimator
        self.xgb_estimator = xgb_estimator
        self.w_lr = float(w_lr) / weight_sum
        self.w_xgb = float(w_xgb) / weight_sum
        self.classes_ = np.array([0, 1], dtype=int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return weighted soft-voting class probabilities ``[P(0), P(1)]``."""
        p_lr = np.asarray(self.lr_estimator.predict_proba(X), dtype=float)
        p_xgb = np.asarray(self.xgb_estimator.predict_proba(X), dtype=float)
        p_ens = self.w_lr * p_lr + self.w_xgb * p_xgb
        return np.clip(p_ens, 0.0, 1.0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict binary labels at default 0.50 probability threshold."""
        return (self.predict_proba(X)[:, 1] >= 0.50).astype(int)


def fit_calibrated_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = RANDOM_STATE,
) -> CalibratedClassifierCV:
    """Fit a Platt-calibrated XGBoost classifier strictly on training data via StratifiedKFold."""
    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))
    cv_splits = max(2, min(5, n_pos, n_neg))
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    scale_pos_weight = float(n_neg) / float(max(n_pos, 1))

    base_xgb = XGBClassifier(
        n_estimators=150,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=1,
    )
    calibrated_xgb = CalibratedClassifierCV(
        estimator=base_xgb,
        method="sigmoid",
        cv=cv,
    )
    calibrated_xgb.fit(X_train, y_train)
    return calibrated_xgb


def fit_calibrated_soft_voting(
    X_train: np.ndarray,
    y_train: np.ndarray,
    w_lr: float = 0.5,
    w_xgb: float = 0.5,
    random_state: int = RANDOM_STATE,
) -> SoftVotingEnsemble:
    """Fit leak-free calibrated Logistic Regression + XGBoost soft voting ensemble."""
    lr_cal = fit_calibrated_classical_stage1(
        X_train,
        y_train,
        random_state=random_state,
        stage1_model="logreg",
    )
    xgb_cal = fit_calibrated_xgboost(
        X_train,
        y_train,
        random_state=random_state,
    )
    return SoftVotingEnsemble(
        lr_estimator=lr_cal,
        xgb_estimator=xgb_cal,
        w_lr=w_lr,
        w_xgb=w_xgb,
    )


def fit_calibrated_classical_stage1(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = RANDOM_STATE,
    stage1_model: str = "logreg",
    w_lr: float = 0.5,
    w_xgb: float = 0.5,
) -> Any:
    """Fit a leak-free Platt-calibrated Stage-1 classifier (logreg, xgboost, or soft_voting)."""
    if stage1_model not in VALID_STAGE1_MODELS:
        raise ValueError(
            f"Unsupported stage1_model={stage1_model!r}; expected one of {VALID_STAGE1_MODELS}."
        )
    if stage1_model == "xgboost":
        return fit_calibrated_xgboost(X_train, y_train, random_state=random_state)
    if stage1_model == "soft_voting":
        return fit_calibrated_soft_voting(
            X_train,
            y_train,
            w_lr=w_lr,
            w_xgb=w_xgb,
            random_state=random_state,
        )

    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))
    cv_splits = max(2, min(5, n_pos, n_neg))
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

    base_lr = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=random_state,
    )
    calibrated_clf = CalibratedClassifierCV(
        estimator=base_lr,
        method="sigmoid",
        cv=cv,
    )
    calibrated_clf.fit(X_train, y_train)
    return calibrated_clf


def build_stage2_qsvm_scorer(
    X_train: np.ndarray,
    y_train: np.ndarray,
    quantum_kernel: Callable[[np.ndarray, np.ndarray], float],
    state_qnode: Callable[[np.ndarray], np.ndarray] | None,
    kernel_mode: str = "auto",
    reduction: str = "pca",
    n_qubits: int = N_QUBITS,
    shots: int | None = None,
    device_name: str = "lightning.qubit",
    random_state: int = RANDOM_STATE,
) -> Callable[[np.ndarray], tuple[float, float]]:
    """Fit cached Stage-2 4-qubit QSVM on training data and return a (prob, margin) scorer."""
    backend_cfg = QuantumBackendConfig(
        backend=device_name,
        n_qubits=n_qubits,
        shots=shots,
        seed=random_state,
    )
    stage2_model = Stage2QuantumSVM(
        reduction=reduction,
        kernel_mode=kernel_mode,
        backend_config=backend_cfg,
        random_state=random_state,
        quantum_kernel=quantum_kernel,
        state_qnode=state_qnode,
    ).fit(X_train, y_train)

    def _score_single(x_sample: np.ndarray) -> tuple[float, float]:
        x_2d = np.asarray(x_sample, dtype=float).reshape(1, -1)
        probs, margins = stage2_model.predict_proba_and_margin(x_2d)
        return float(probs[0]), float(margins[0])

    return _score_single


def score_with_fallback(
    X: np.ndarray,
    classical_stage1: Any,
    qsvm_scorer: Callable[[np.ndarray], Any],
    low_band: float = 0.20,
    high_band: float = 0.80,
    timeout_s: float = 2.0,
    blend_weight: float = 0.5,
    stage1_coef: np.ndarray | None = None,
    feature_names: list[str] | None = None,
    threshold: float | None = None,
    shadow_mode: bool = False,
    circuit_breaker: CircuitBreaker | None = None,
    failure_threshold: int = 3,
    cooldown_s: float = 30.0,
    tier_low_threshold: float | None = None,
    tier_high_threshold: float | None = None,
) -> FallbackScoreResult:
    """Wrap Stage-2 QSVM inference with a gray-zone band, timeout guard, and fallback.

    Transactions whose calibrated Stage-1 classical probability falls outside
    ``[low_band, high_band]`` take the fast classical path without invoking QSVM.
    Transactions inside ``[low_band, high_band]`` are escalated to ``qsvm_scorer``
    under a strict wall-clock ``timeout_s`` deadline; any timeout, exception, or
    non-finite quantum score automatically falls back to the calibrated Stage-1
    classical probability.
    """
    if not (0.0 <= low_band < high_band <= 1.0):
        raise ValueError(
            f"Expected 0.0 <= low_band < high_band <= 1.0; got [{low_band}, {high_band}]."
        )
    resolved_tier_low = (
        float(low_band) if tier_low_threshold is None else float(tier_low_threshold)
    )
    resolved_tier_high = (
        float(high_band) if tier_high_threshold is None else float(tier_high_threshold)
    )
    if not (0.0 <= resolved_tier_low < resolved_tier_high <= 1.0):
        raise ValueError(
            f"Expected 0.0 <= tier_low_threshold < tier_high_threshold <= 1.0; "
            f"got [{resolved_tier_low}, {resolved_tier_high}]."
        )
    if timeout_s <= 0.0:
        raise ValueError(f"timeout_s must be positive; got {timeout_s}.")
    if not (0.0 <= blend_weight <= 1.0):
        raise ValueError(f"blend_weight must be in [0.0, 1.0]; got {blend_weight}.")

    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(1, -1)
    n_samples = X_arr.shape[0]

    has_stage1_model = hasattr(classical_stage1, "predict_proba")
    precomputed_probs: np.ndarray | None = None
    if not has_stage1_model:
        precomputed_probs = np.asarray(classical_stage1, dtype=float).ravel()
        if precomputed_probs.shape[0] != n_samples:
            raise ValueError(
                f"classical_stage1 probability length ({precomputed_probs.shape[0]}) "
                f"does not match X sample count ({n_samples})."
            )

    y_prob = np.empty(n_samples, dtype=float)
    classical_prob = np.empty(n_samples, dtype=float)
    escalated_mask = np.zeros(n_samples, dtype=bool)
    fallback_mask = np.zeros(n_samples, dtype=bool)
    latencies_ms = np.empty(n_samples, dtype=float)
    qsvm_decision_margins = np.full(n_samples, np.nan, dtype=float)
    per_sample_reasons: list[list[str]] = []
    fallback_reasons: list[str] = []
    circuit_states: list[str] = []
    decision_tiers: list[str] = []
    recommended_actions: list[str] = []

    cb = circuit_breaker or CircuitBreaker(
        failure_threshold=failure_threshold,
        cooldown_s=cooldown_s,
    )

    resolved_coef = (
        np.asarray(stage1_coef, dtype=float).ravel()
        if stage1_coef is not None
        else extract_stage1_linear_coef(classical_stage1)
    )

    executor = ThreadPoolExecutor(max_workers=1)
    try:
        for idx in range(n_samples):
            t_start = time.perf_counter()
            x_row = X_arr[idx]

            if has_stage1_model:
                p_cls = float(classical_stage1.predict_proba(x_row.reshape(1, -1))[0, 1])
            else:
                assert precomputed_probs is not None
                p_cls = float(precomputed_probs[idx])
            p_cls = float(np.clip(p_cls, 0.0, 1.0))
            classical_prob[idx] = p_cls

            fast_circuit_short_circuit = False
            if low_band <= p_cls <= high_band:
                escalated_mask[idx] = True
                allowed, pre_state = cb.allow_request()
                if not allowed:
                    # Circuit is OPEN (or HALF_OPEN probe busy): route immediately to
                    # Stage-1 calibrated classical probability without waiting timeout_s.
                    fast_circuit_short_circuit = True
                    fallback_mask[idx] = True
                    y_prob[idx] = p_cls
                    reason = f"sample={idx}:circuit_breaker_{pre_state.lower()}"
                    fallback_reasons.append(reason)
                    circuit_states.append(pre_state)
                else:
                    q_t0 = time.perf_counter()
                    future = executor.submit(qsvm_scorer, x_row)
                    try:
                        raw_q = future.result(timeout=timeout_s)
                        q_elapsed = time.perf_counter() - q_t0
                        if q_elapsed > timeout_s:
                            raise TimeoutError(
                                f"Stage-2 QSVM exceeded timeout ({q_elapsed:.4f}s > {timeout_s:.4f}s)"
                            )
                        if isinstance(raw_q, tuple) and len(raw_q) == 2:
                            p_q = float(raw_q[0])
                            q_margin = float(raw_q[1])
                        else:
                            p_q = float(np.asarray(raw_q, dtype=float).ravel()[0])
                            p_clip = float(np.clip(p_q, 1e-6, 1.0 - 1e-6))
                            q_margin = float(np.log(p_clip / (1.0 - p_clip)))
                        if not (np.isfinite(p_q) and np.isfinite(q_margin)):
                            raise ValueError(
                                f"Non-finite QSVM output: prob={p_q}, margin={q_margin}"
                            )
                        p_q = float(np.clip(p_q, 0.0, 1.0))
                        qsvm_decision_margins[idx] = q_margin
                        y_prob[idx] = (1.0 - blend_weight) * p_cls + blend_weight * p_q
                        post_state = cb.record_success()
                        circuit_states.append(post_state)
                    except (FuturesTimeoutError, TimeoutError) as exc:
                        fallback_mask[idx] = True
                        y_prob[idx] = p_cls
                        reason = f"sample={idx}:timeout({timeout_s:.3f}s)"
                        fallback_reasons.append(reason)
                        post_state = cb.record_failure(f"timeout({timeout_s:.3f}s)")
                        circuit_states.append(post_state)
                        logger.warning(
                            "Stage-2 QSVM timeout on sample %d (%s); circuit=%s; falling back to calibrated classical p=%.4f",
                            idx,
                            exc,
                            post_state,
                            p_cls,
                        )
                        # Abandon hung worker thread without blocking and replace executor.
                        executor.shutdown(wait=False, cancel_futures=True)
                        executor = ThreadPoolExecutor(max_workers=1)
                    except Exception as exc:  # noqa: BLE001
                        fallback_mask[idx] = True
                        y_prob[idx] = p_cls
                        reason = f"sample={idx}:exception({type(exc).__name__})"
                        fallback_reasons.append(reason)
                        post_state = cb.record_failure(f"exception({type(exc).__name__})")
                        circuit_states.append(post_state)
                        logger.warning(
                            "Stage-2 QSVM exception on sample %d (%s: %s); circuit=%s; falling back to calibrated classical p=%.4f",
                            idx,
                            type(exc).__name__,
                            exc,
                            post_state,
                            p_cls,
                        )
            else:
                y_prob[idx] = p_cls
                circuit_states.append(cb.state)

            margin_val = (
                float(qsvm_decision_margins[idx])
                if np.isfinite(qsvm_decision_margins[idx])
                else None
            )
            codes = build_dispute_reason_codes(
                x_scaled=x_row,
                classical_prob=p_cls,
                low_band=low_band,
                high_band=high_band,
                escalated=bool(escalated_mask[idx]),
                fallback_used=bool(fallback_mask[idx]),
                stage1_coef=resolved_coef,
                feature_names=feature_names,
                qsvm_decision_margin=margin_val,
                fraud_prob=float(y_prob[idx]),
                threshold=threshold,
                shadow_mode=shadow_mode,
            )
            if fast_circuit_short_circuit:
                insert_pos = 2 if len(codes) >= 2 else len(codes)
                codes.insert(insert_pos, "CIRCUIT_BREAKER_OPEN_FAST_FALLBACK")
            tier, action, tier_code = classify_decision_tier(
                float(y_prob[idx]),
                tier_low_threshold=resolved_tier_low,
                tier_high_threshold=resolved_tier_high,
            )
            decision_tiers.append(tier)
            recommended_actions.append(action)
            codes.append(tier_code)
            per_sample_reasons.append(codes)
            latencies_ms[idx] = (time.perf_counter() - t_start) * 1000.0
    finally:
        executor.shutdown(wait=False, cancel_futures=True)

    escalated_count = int(np.sum(escalated_mask))
    escalation_rate = float(np.mean(escalated_mask)) if n_samples > 0 else 0.0
    fallback_count = int(np.sum(fallback_mask))
    p95_latency_ms = float(np.percentile(latencies_ms, 95)) if n_samples > 0 else 0.0

    return FallbackScoreResult(
        y_prob=y_prob,
        classical_prob=classical_prob,
        escalated_mask=escalated_mask,
        fallback_mask=fallback_mask,
        latencies_ms=latencies_ms,
        escalated_count=escalated_count,
        escalation_rate=escalation_rate,
        fallback_count=fallback_count,
        p95_latency_ms=p95_latency_ms,
        low_band=low_band,
        high_band=high_band,
        timeout_s=timeout_s,
        fallback_reasons=fallback_reasons,
        reason_codes=per_sample_reasons,
        qsvm_decision_margins=qsvm_decision_margins,
        circuit_states=circuit_states,
        circuit_state=cb.state,
        decision_tiers=decision_tiers,
        recommended_actions=recommended_actions,
        tier_low_threshold=resolved_tier_low,
        tier_high_threshold=resolved_tier_high,
    )


def compute_two_stage_oof_probabilities(
    X_train: np.ndarray,
    y_train: np.ndarray,
    quantum_kernel: Callable[[np.ndarray, np.ndarray], float],
    state_qnode: Callable[[np.ndarray], np.ndarray],
    low_band: float = 0.20,
    high_band: float = 0.80,
    timeout_s: float = 2.0,
    blend_weight: float = 0.5,
    kernel_mode: str = "auto",
    reduction: str = "pca",
    stage1_model: str = "logreg",
    w_lr: float = 0.5,
    w_xgb: float = 0.5,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> np.ndarray:
    """Compute stratified out-of-fold validation probabilities on the training split."""
    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))
    resolved_splits = max(2, min(n_splits, n_pos, n_neg))

    skf = StratifiedKFold(
        n_splits=resolved_splits,
        shuffle=True,
        random_state=random_state,
    )
    oof_prob = np.zeros(len(y_train), dtype=float)

    for fold_idx, (tr_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
        X_tr_fold, y_tr_fold = X_train[tr_idx], y_train[tr_idx]
        X_val_fold = X_train[val_idx]

        stage1_fold = fit_calibrated_classical_stage1(
            X_tr_fold,
            y_tr_fold,
            random_state=random_state + fold_idx,
            stage1_model=stage1_model,
            w_lr=w_lr,
            w_xgb=w_xgb,
        )
        stage2_fold_scorer = build_stage2_qsvm_scorer(
            X_tr_fold,
            y_tr_fold,
            quantum_kernel=quantum_kernel,
            state_qnode=state_qnode,
            kernel_mode=kernel_mode,
            reduction=reduction,
            random_state=random_state + fold_idx,
        )
        fold_res = score_with_fallback(
            X_val_fold,
            stage1_fold,
            stage2_fold_scorer,
            low_band=low_band,
            high_band=high_band,
            timeout_s=timeout_s,
            blend_weight=blend_weight,
        )
        oof_prob[val_idx] = fold_res.y_prob

    return oof_prob


def run_guardrailed_two_stage(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    fn_cost: float = 10.0,
    fp_cost: float = 1.0,
    low_band: float = 0.20,
    high_band: float = 0.80,
    timeout_s: float = 2.0,
    blend_weight: float = 0.5,
    n_layers: int = 2,
    kernel_mode: str = "auto",
    reduction: str = "pca",
    stage1_model: str = "logreg",
    w_lr: float = 0.5,
    w_xgb: float = 0.5,
    device_name: str = "lightning.qubit",
    oof_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> GuardrailBenchmarkResult:
    """Fit calibrated Stage-1 + Stage-2 QSVM, tune threshold on OOF, and score test split."""
    if reduction not in VALID_REDUCTION_MODES:
        raise ValueError(
            f"Unsupported reduction={reduction!r}; expected one of {VALID_REDUCTION_MODES}."
        )
    if stage1_model not in VALID_STAGE1_MODELS:
        raise ValueError(
            f"Unsupported stage1_model={stage1_model!r}; expected one of {VALID_STAGE1_MODELS}."
        )
    t0 = time.perf_counter()
    _, _, state_qnode, quantum_kernel = build_quantum_kernel_components(
        n_qubits=N_QUBITS,
        n_layers=n_layers,
        device_name=device_name,
    )

    oof_prob = compute_two_stage_oof_probabilities(
        X_train=X_train,
        y_train=y_train,
        quantum_kernel=quantum_kernel,
        state_qnode=state_qnode,
        low_band=low_band,
        high_band=high_band,
        timeout_s=timeout_s,
        blend_weight=blend_weight,
        kernel_mode=kernel_mode,
        reduction=reduction,
        stage1_model=stage1_model,
        w_lr=w_lr,
        w_xgb=w_xgb,
        n_splits=oof_splits,
        random_state=random_state,
    )
    tuned_threshold = tune_threshold_for_cost(
        y_train,
        oof_prob,
        fn_cost=fn_cost,
        fp_cost=fp_cost,
    )
    oof_default_cost = compute_expected_cost(
        y_train, (oof_prob >= 0.50).astype(int), fn_cost=fn_cost, fp_cost=fp_cost
    )
    oof_tuned_cost = compute_expected_cost(
        y_train, (oof_prob >= tuned_threshold).astype(int), fn_cost=fn_cost, fp_cost=fp_cost
    )

    stage1_clf = fit_calibrated_classical_stage1(
        X_train,
        y_train,
        random_state=random_state,
        stage1_model=stage1_model,
        w_lr=w_lr,
        w_xgb=w_xgb,
    )
    stage2_scorer = build_stage2_qsvm_scorer(
        X_train,
        y_train,
        quantum_kernel=quantum_kernel,
        state_qnode=state_qnode,
        kernel_mode=kernel_mode,
        reduction=reduction,
        random_state=random_state,
    )

    scoring = score_with_fallback(
        X_test,
        stage1_clf,
        stage2_scorer,
        low_band=low_band,
        high_band=high_band,
        timeout_s=timeout_s,
        blend_weight=blend_weight,
    )
    runtime_s = time.perf_counter() - t0

    y_pred_default = (scoring.y_prob >= 0.50).astype(int)
    y_pred_tuned = (scoring.y_prob >= tuned_threshold).astype(int)

    default_metrics = evaluate_model(
        "Two-Stage Guardrailed (t=0.50)",
        y_test,
        y_pred_default,
        scoring.y_prob,
    )
    tuned_metrics = evaluate_model(
        f"Two-Stage Guardrailed (t={tuned_threshold:.4f})",
        y_test,
        y_pred_tuned,
        scoring.y_prob,
    )
    default_cost = compute_expected_cost(
        y_test, y_pred_default, fn_cost=fn_cost, fp_cost=fp_cost
    )
    tuned_cost = compute_expected_cost(
        y_test, y_pred_tuned, fn_cost=fn_cost, fp_cost=fp_cost
    )

    logger.info(
        "Field guardrails telemetry | tuned_threshold=%.4f | escalation_rate=%.4f (%d/%d) | "
        "fallback_count=%d | p95_latency_ms=%.3f | default_0.50_cost=%.1f (F1=%.4f) | "
        "cost_tuned_cost=%.1f (F1=%.4f)",
        tuned_threshold,
        scoring.escalation_rate,
        scoring.escalated_count,
        len(y_test),
        scoring.fallback_count,
        scoring.p95_latency_ms,
        default_cost,
        default_metrics.f1,
        tuned_cost,
        tuned_metrics.f1,
    )

    return GuardrailBenchmarkResult(
        tuned_threshold=tuned_threshold,
        fn_cost=fn_cost,
        fp_cost=fp_cost,
        oof_prob=oof_prob,
        oof_default_cost=oof_default_cost,
        oof_tuned_cost=oof_tuned_cost,
        escalation_rate=scoring.escalation_rate,
        escalated_count=scoring.escalated_count,
        test_count=len(y_test),
        fallback_count=scoring.fallback_count,
        p95_latency_ms=scoring.p95_latency_ms,
        low_band=low_band,
        high_band=high_band,
        timeout_s=timeout_s,
        default_metrics=default_metrics,
        tuned_metrics=tuned_metrics,
        default_cost=default_cost,
        tuned_cost=tuned_cost,
        runtime_s=runtime_s,
        scoring=scoring,
        stage1_model=stage1_model,
        w_lr=w_lr,
        w_xgb=w_xgb,
    )


def run_guardrail_self_checks() -> None:
    """Verify cost tuning, gray-zone routing, timeout fallback, and exception fallback."""
    rng = np.random.default_rng(RANDOM_STATE)
    y_syn = np.array([0] * 90 + [1] * 10, dtype=int)
    p_syn = np.concatenate([rng.uniform(0.01, 0.18, 90), rng.uniform(0.22, 0.45, 10)])
    t_opt = tune_threshold_for_cost(y_syn, p_syn, fn_cost=10.0, fp_cost=1.0)
    cost_050 = compute_expected_cost(y_syn, (p_syn >= 0.50).astype(int), 10.0, 1.0)
    cost_opt = compute_expected_cost(y_syn, (p_syn >= t_opt).astype(int), 10.0, 1.0)
    assert 0.18 <= t_opt <= 0.23, f"Expected threshold between 0.18 and 0.23, got {t_opt:.4f}"
    assert cost_opt < cost_050, f"Expected tuned cost ({cost_opt}) < 0.50 cost ({cost_050})"

    # Gray-zone + exception fallback check
    X_dummy = np.zeros((4, 4), dtype=float)
    cls_probs = np.array([0.05, 0.35, 0.65, 0.92], dtype=float)
    calls: list[int] = []

    def _flaky_qsvm(_x: np.ndarray) -> float:
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("Simulated QPU backend error")
        return 0.85

    res_exc = score_with_fallback(
        X_dummy, cls_probs, _flaky_qsvm, low_band=0.20, high_band=0.80, timeout_s=2.0
    )
    assert len(calls) == 2, f"Expected exactly 2 gray-zone escalations, got {len(calls)}"
    assert res_exc.escalated_count == 2
    assert np.isclose(res_exc.escalation_rate, 0.50)
    assert res_exc.fallback_count == 1
    assert np.isclose(res_exc.y_prob[0], 0.05)
    assert np.isclose(res_exc.y_prob[1], 0.5 * 0.35 + 0.5 * 0.85)
    assert np.isclose(res_exc.y_prob[2], 0.65)  # exception -> classical fallback
    assert np.isclose(res_exc.y_prob[3], 0.92)
    assert len(res_exc.reason_codes) == 4
    assert any("STAGE1_TOP1_" in c for c in res_exc.reason_codes[0])
    assert any("qsvm_decision_margin=" in c for c in res_exc.reason_codes[1])
    assert not any("qsvm_decision_margin=" in c for c in res_exc.reason_codes[2])

    # 3-tier boundary checks (APPROVE, REVIEW, BLOCK)
    boundary_cases = [
        (0.0, TIER_APPROVE, "ALLOW", "TIER_APPROVE"),
        (0.1999, TIER_APPROVE, "ALLOW", "TIER_APPROVE"),
        (0.20, TIER_REVIEW, "STEP_UP_OR_REVIEW", "TIER_REVIEW_STEP_UP"),
        (0.50, TIER_REVIEW, "STEP_UP_OR_REVIEW", "TIER_REVIEW_STEP_UP"),
        (0.7999, TIER_REVIEW, "STEP_UP_OR_REVIEW", "TIER_REVIEW_STEP_UP"),
        (0.80, TIER_BLOCK, "DENY", "TIER_BLOCK"),
        (1.0, TIER_BLOCK, "DENY", "TIER_BLOCK"),
    ]
    for p_val, exp_tier, exp_action, exp_code in boundary_cases:
        got_tier, got_action, got_code = classify_decision_tier(p_val, 0.20, 0.80)
        assert (got_tier, got_action, got_code) == (exp_tier, exp_action, exp_code), (
            f"Boundary p={p_val} expected {(exp_tier, exp_action, exp_code)}, "
            f"got {(got_tier, got_action, got_code)}"
        )

    assert res_exc.decision_tiers == [TIER_APPROVE, TIER_REVIEW, TIER_REVIEW, TIER_BLOCK]
    assert res_exc.recommended_actions == ["ALLOW", "STEP_UP_OR_REVIEW", "STEP_UP_OR_REVIEW", "DENY"]
    assert "TIER_APPROVE" in res_exc.reason_codes[0]
    assert "TIER_REVIEW_STEP_UP" in res_exc.reason_codes[1]
    assert "TIER_REVIEW_STEP_UP" in res_exc.reason_codes[2]  # exception fallback maps cleanly
    assert "TIER_BLOCK" in res_exc.reason_codes[3]

    # Timeout fallback check (strict deadline without blocking caller)
    def _slow_qsvm(_x: np.ndarray) -> float:
        time.sleep(0.25)
        return 0.99

    t0 = time.perf_counter()
    res_to = score_with_fallback(
        np.zeros((2, 4), dtype=float),
        np.array([0.10, 0.45], dtype=float),
        _slow_qsvm,
        low_band=0.20,
        high_band=0.80,
        timeout_s=0.05,
    )
    wall = time.perf_counter() - t0
    assert res_to.escalated_count == 1
    assert res_to.fallback_count == 1
    assert np.isclose(res_to.y_prob[1], 0.45)
    assert res_to.decision_tiers == [TIER_APPROVE, TIER_REVIEW]
    assert res_to.recommended_actions == ["ALLOW", "STEP_UP_OR_REVIEW"]
    assert "TIER_REVIEW_STEP_UP" in res_to.reason_codes[1]
    assert wall < 0.20, f"Timeout guard blocked too long ({wall:.3f}s)"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Field guardrails (OOF cost threshold tuning + Stage-2 QSVM fallback)."
    )
    parser.add_argument("--smoke-test", action="store_true", help="Run fast guardrail assertions.")
    parser.add_argument("--train-samples", type=int, default=350)
    parser.add_argument("--test-samples", type=int, default=150)
    parser.add_argument("--fn-cost", type=float, default=10.0)
    parser.add_argument("--fp-cost", type=float, default=1.0)
    parser.add_argument("--low-band", type=float, default=0.20)
    parser.add_argument("--high-band", type=float, default=0.80)
    parser.add_argument("--timeout-s", type=float, default=2.0)
    parser.add_argument("--reduction", choices=list(VALID_REDUCTION_MODES), default="pca")
    parser.add_argument("--stage1-model", choices=list(VALID_STAGE1_MODELS), default="logreg")
    parser.add_argument("--w-lr", type=float, default=0.5)
    parser.add_argument("--w-xgb", type=float, default=0.5)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    )

    run_guardrail_self_checks()
    if args.smoke_test:
        print(
            "Field guardrail self-checks : PASSED "
            "(cost tuning, gray-zone, 3-tier APPROVE/REVIEW/BLOCK, timeout, exception fallback)"
        )
        return

    X, y, _ = load_fraud_dataset(data_path=DEFAULT_DATA_PATH, random_state=RANDOM_STATE)
    X_tr_full, X_te_full, y_tr_full, y_te_full, _ = prepare_stratified_splits(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    min_tr_pos = max(4, int(round(0.06 * args.train_samples)))
    min_te_pos = max(2, int(round(0.06 * args.test_samples)))
    X_tr, y_tr = select_stratified_subset(
        X_tr_full, y_tr_full, args.train_samples, min_positives=min_tr_pos, random_state=RANDOM_STATE
    )
    X_te, y_te = select_stratified_subset(
        X_te_full, y_te_full, args.test_samples, min_positives=min_te_pos, random_state=RANDOM_STATE + 1
    )

    res = run_guardrailed_two_stage(
        X_tr,
        y_tr,
        X_te,
        y_te,
        fn_cost=args.fn_cost,
        fp_cost=args.fp_cost,
        low_band=args.low_band,
        high_band=args.high_band,
        timeout_s=args.timeout_s,
        reduction=args.reduction,
        stage1_model=args.stage1_model,
        w_lr=args.w_lr,
        w_xgb=args.w_xgb,
    )
    print(f"stage1_model    : {res.stage1_model} (w_lr={res.w_lr:.2f}, w_xgb={res.w_xgb:.2f})")
    print(f"tuned_threshold : {res.tuned_threshold:.4f}")
    print(f"escalation_rate : {res.escalation_rate:.4f} ({res.escalated_count}/{res.test_count})")
    print(f"fallback_count  : {res.fallback_count}")
    print(f"p95_latency_ms  : {res.p95_latency_ms:.3f}")


if __name__ == "__main__":
    main()
