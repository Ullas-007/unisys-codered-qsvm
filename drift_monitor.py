"""Production drift monitoring for the Two-Stage (Classical + QSVM) fraud pipeline.

Implements:
  1. Population Stability Index (PSI) computation on the top 4 fraud-relevant
     features (selected strictly on the training reference split via mutual
     information or explicit indices) between training reference data and
     incoming test/live batches.
  2. Stage-2 quantum escalation rate shift detection against a baseline rate,
     flagging shifts exceeding ±15% from baseline.
  3. Structured JSON alert emission (to logger, stdout, and optional JSONL file)
     whenever feature PSI or Stage-2 escalation rate drift is detected.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, mutual_info_classif

from data_and_baselines import (
    DEFAULT_DATA_PATH,
    RANDOM_STATE,
    load_fraud_dataset,
    prepare_stratified_splits,
)
from field_guardrails import fit_calibrated_classical_stage1
from qsvm_fraud import select_stratified_subset

TOP_K_FEATURES = 4
DEFAULT_PSI_THRESHOLD = 0.20
DEFAULT_PSI_WARNING = 0.10
DEFAULT_ESCALATION_TOLERANCE = 0.15

logger = logging.getLogger("drift_monitor")
logger.addHandler(logging.NullHandler())


@dataclass(frozen=True)
class FeaturePSIResult:
    """PSI evaluation result for a single monitored feature."""

    feature: str
    index: int
    psi: float
    severity: str
    drifted: bool


@dataclass(frozen=True)
class DriftReport:
    """Complete feature PSI and Stage-2 escalation drift evaluation report."""

    timestamp: str
    drift_detected: bool
    feature_drift_detected: bool
    escalation_drift_detected: bool
    top_features: list[FeaturePSIResult]
    max_psi: float
    psi_threshold: float
    baseline_escalation_rate: float
    current_escalation_rate: float
    escalation_abs_shift: float
    escalation_rel_shift: float
    escalation_tolerance: float
    shift_mode: str
    alerts: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        """Serialize drift report into a JSON-compatible dictionary."""
        return {
            "timestamp": self.timestamp,
            "drift_detected": self.drift_detected,
            "feature_drift_detected": self.feature_drift_detected,
            "escalation_drift_detected": self.escalation_drift_detected,
            "max_psi": round(self.max_psi, 6),
            "psi_threshold": self.psi_threshold,
            "top_features": [
                {
                    "feature": f.feature,
                    "index": f.index,
                    "psi": round(f.psi, 6),
                    "severity": f.severity,
                    "drifted": f.drifted,
                }
                for f in self.top_features
            ],
            "escalation": {
                "baseline_rate": round(self.baseline_escalation_rate, 6),
                "current_rate": round(self.current_escalation_rate, 6),
                "abs_shift": round(self.escalation_abs_shift, 6),
                "rel_shift": round(self.escalation_rel_shift, 6),
                "tolerance": self.escalation_tolerance,
                "shift_mode": self.shift_mode,
                "drifted": self.escalation_drift_detected,
            },
            "alerts": self.alerts,
        }

    def to_json(self, indent: int | None = None) -> str:
        """Render drift report as a structured JSON string."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)


def compute_feature_psi(
    ref_values: np.ndarray,
    cur_values: np.ndarray,
    n_bins: int = 10,
    eps: float = 1e-4,
) -> float:
    """Compute Population Stability Index (PSI) between 1D reference and incoming arrays.

    Quantile bin boundaries are derived strictly from ``ref_values`` with open
    ``(-inf, +inf)`` outer edges so out-of-range incoming values are captured cleanly.
    """
    ref = np.asarray(ref_values, dtype=float).ravel()
    cur = np.asarray(cur_values, dtype=float).ravel()

    if ref.size == 0 or cur.size == 0:
        raise ValueError("ref_values and cur_values must both be non-empty.")
    if not (np.all(np.isfinite(ref)) and np.all(np.isfinite(cur))):
        raise ValueError("ref_values and cur_values must contain finite values.")
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2; got {n_bins}.")

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if edges.size < 3:
        center = float(ref[0])
        edges = np.array([center - 1e-6, center, center + 1e-6], dtype=float)
    edges = edges.astype(float, copy=True)
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    ref_props = np.clip(ref_counts / float(ref.size), eps, None)
    cur_props = np.clip(cur_counts / float(cur.size), eps, None)
    ref_props = ref_props / np.sum(ref_props)
    cur_props = cur_props / np.sum(cur_props)

    psi = float(np.sum((cur_props - ref_props) * np.log(cur_props / ref_props)))
    return max(0.0, psi)


def select_top_k_feature_indices(
    X_ref: np.ndarray,
    y_ref: np.ndarray | None = None,
    k: int = TOP_K_FEATURES,
    feature_indices: list[int] | None = None,
    random_state: int = RANDOM_STATE,
) -> list[int]:
    """Identify top ``k`` features strictly from training reference data."""
    X_arr = np.asarray(X_ref, dtype=float)
    if X_arr.ndim != 2:
        raise ValueError(f"Expected 2D X_ref; got shape {X_arr.shape}.")
    n_features = X_arr.shape[1]
    k_eff = min(k, n_features)

    if feature_indices is not None:
        if len(feature_indices) == 0 or len(feature_indices) > n_features:
            raise ValueError(f"Invalid feature_indices={feature_indices} for {n_features} features.")
        if any(idx < 0 or idx >= n_features for idx in feature_indices):
            raise ValueError(f"feature_indices out of bounds [0, {n_features - 1}]: {feature_indices}")
        return [int(i) for i in feature_indices]

    if n_features <= k_eff:
        return list(range(n_features))

    if y_ref is not None:
        y_arr = np.asarray(y_ref, dtype=int).ravel()
        selector = SelectKBest(
            score_func=partial(mutual_info_classif, random_state=random_state),
            k=k_eff,
        )
        selector.fit(X_arr, y_arr)
        return selector.get_support(indices=True).astype(int).tolist()

    variances = np.var(X_arr, axis=0)
    top_idx = np.argsort(variances)[::-1][:k_eff]
    return sorted(int(i) for i in top_idx)


def check_escalation_rate_shift(
    baseline_rate: float,
    current_rate: float,
    tolerance: float = DEFAULT_ESCALATION_TOLERANCE,
    shift_mode: str = "relative",
) -> tuple[bool, float, float]:
    """Check whether Stage-2 escalation rate shifted by more than ±15% from baseline.

    Args:
        baseline_rate: Reference Stage-2 escalation rate in ``[0, 1]``.
        current_rate: Incoming batch Stage-2 escalation rate in ``[0, 1]``.
        tolerance: Drift threshold (default ``0.15`` for ±15%).
        shift_mode: ``"relative"`` checks ``|cur - base| / base > tolerance``
            (falling back to ``|cur - base| > tolerance`` if ``baseline_rate == 0``);
            ``"absolute"`` checks ``|cur - base| > tolerance``.

    Returns:
        ``(drifted, abs_shift, rel_shift)``.
    """
    if not (0.0 <= baseline_rate <= 1.0 and 0.0 <= current_rate <= 1.0):
        raise ValueError(
            f"Escalation rates must lie in [0, 1]; got baseline={baseline_rate}, current={current_rate}."
        )
    if tolerance < 0.0:
        raise ValueError(f"tolerance must be non-negative; got {tolerance}.")

    abs_shift = float(current_rate - baseline_rate)
    if baseline_rate > 1e-9:
        rel_shift = float(abs_shift / baseline_rate)
    else:
        rel_shift = 0.0 if abs(abs_shift) <= 1e-9 else float("inf")

    if shift_mode == "relative":
        if baseline_rate > 1e-9:
            drifted = abs(rel_shift) > tolerance
        else:
            drifted = abs(abs_shift) > tolerance
    elif shift_mode == "absolute":
        drifted = abs(abs_shift) > tolerance
    else:
        raise ValueError(f"Unsupported shift_mode={shift_mode!r}; expected 'relative' or 'absolute'.")

    return bool(drifted), abs_shift, rel_shift


def evaluate_drift(
    X_ref: np.ndarray | pd.DataFrame,
    X_incoming: np.ndarray | pd.DataFrame,
    baseline_escalation_rate: float,
    current_escalation_rate: float,
    y_ref: np.ndarray | None = None,
    feature_names: list[str] | None = None,
    feature_indices: list[int] | None = None,
    top_k: int = TOP_K_FEATURES,
    n_bins: int = 10,
    psi_threshold: float = DEFAULT_PSI_THRESHOLD,
    psi_warning: float = DEFAULT_PSI_WARNING,
    escalation_tolerance: float = DEFAULT_ESCALATION_TOLERANCE,
    shift_mode: str = "relative",
    emit_alerts: bool = True,
    alert_log_path: Path | None = None,
    random_state: int = RANDOM_STATE,
) -> DriftReport:
    """Compute top-4 feature PSI + Stage-2 escalation shift and emit JSON alerts on drift."""
    if isinstance(X_ref, pd.DataFrame):
        resolved_names = list(X_ref.columns)
        X_ref_arr = X_ref.to_numpy(dtype=float)
    else:
        X_ref_arr = np.asarray(X_ref, dtype=float)
        if feature_names is not None:
            resolved_names = list(feature_names)
        elif X_ref_arr.ndim == 2 and X_ref_arr.shape[1] == 30:
            resolved_names = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
        else:
            n_cols = X_ref_arr.shape[1] if X_ref_arr.ndim == 2 else 1
            resolved_names = [f"feature_{i}" for i in range(n_cols)]

    X_inc_arr = (
        X_incoming.to_numpy(dtype=float)
        if isinstance(X_incoming, pd.DataFrame)
        else np.asarray(X_incoming, dtype=float)
    )
    if X_ref_arr.ndim != 2 or X_inc_arr.ndim != 2:
        raise ValueError("X_ref and X_incoming must both be 2D arrays or DataFrames.")
    if X_ref_arr.shape[1] != X_inc_arr.shape[1]:
        raise ValueError(
            f"Feature dimension mismatch: X_ref has {X_ref_arr.shape[1]} cols vs "
            f"X_incoming {X_inc_arr.shape[1]} cols."
        )

    chosen_indices = select_top_k_feature_indices(
        X_ref_arr,
        y_ref=y_ref,
        k=top_k,
        feature_indices=feature_indices,
        random_state=random_state,
    )

    now_iso = datetime.now(timezone.utc).isoformat()
    feature_results: list[FeaturePSIResult] = []
    alerts: list[dict[str, Any]] = []

    for idx in chosen_indices:
        fname = resolved_names[idx] if 0 <= idx < len(resolved_names) else f"feature_{idx}"
        psi_val = compute_feature_psi(X_ref_arr[:, idx], X_inc_arr[:, idx], n_bins=n_bins)
        drifted = psi_val >= psi_threshold
        if drifted:
            severity = "critical"
        elif psi_val >= psi_warning:
            severity = "warning"
        else:
            severity = "stable"

        feature_results.append(
            FeaturePSIResult(
                feature=fname,
                index=idx,
                psi=psi_val,
                severity=severity,
                drifted=drifted,
            )
        )
        if drifted:
            alerts.append(
                {
                    "timestamp": now_iso,
                    "alert_type": "FEATURE_PSI_DRIFT",
                    "severity": "HIGH",
                    "feature": fname,
                    "feature_index": idx,
                    "psi": round(psi_val, 6),
                    "threshold": psi_threshold,
                    "message": (
                        f"Feature '{fname}' (idx={idx}) PSI={psi_val:.4f} "
                        f"exceeded threshold {psi_threshold:.4f}."
                    ),
                }
            )

    esc_drifted, abs_shift, rel_shift = check_escalation_rate_shift(
        baseline_rate=baseline_escalation_rate,
        current_rate=current_escalation_rate,
        tolerance=escalation_tolerance,
        shift_mode=shift_mode,
    )
    if esc_drifted:
        rel_pct = 100.0 * rel_shift if np.isfinite(rel_shift) else float("inf")
        alerts.append(
            {
                "timestamp": now_iso,
                "alert_type": "STAGE2_ESCALATION_DRIFT",
                "severity": "HIGH",
                "baseline_escalation_rate": round(baseline_escalation_rate, 6),
                "current_escalation_rate": round(current_escalation_rate, 6),
                "abs_shift": round(abs_shift, 6),
                "rel_shift": round(rel_shift, 6) if np.isfinite(rel_shift) else "inf",
                "tolerance": escalation_tolerance,
                "shift_mode": shift_mode,
                "message": (
                    f"Stage-2 escalation rate shifted from {baseline_escalation_rate:.4f} "
                    f"to {current_escalation_rate:.4f} ({rel_pct:+.2f}% relative, "
                    f"{abs_shift:+.4f} absolute), exceeding ±{100.0 * escalation_tolerance:.1f}% bound."
                ),
            }
        )

    feature_drift_detected = any(f.drifted for f in feature_results)
    drift_detected = feature_drift_detected or esc_drifted
    max_psi = max((f.psi for f in feature_results), default=0.0)

    if drift_detected and emit_alerts:
        for alert in alerts:
            encoded = json.dumps(alert, sort_keys=False)
            logger.warning("DRIFT_ALERT %s", encoded)
            print(encoded)
        if alert_log_path is not None:
            alert_log_path.parent.mkdir(parents=True, exist_ok=True)
            with alert_log_path.open("a", encoding="utf-8") as fh:
                for alert in alerts:
                    fh.write(json.dumps(alert, sort_keys=False) + "\n")

    return DriftReport(
        timestamp=now_iso,
        drift_detected=drift_detected,
        feature_drift_detected=feature_drift_detected,
        escalation_drift_detected=esc_drifted,
        top_features=feature_results,
        max_psi=max_psi,
        psi_threshold=psi_threshold,
        baseline_escalation_rate=baseline_escalation_rate,
        current_escalation_rate=current_escalation_rate,
        escalation_abs_shift=abs_shift,
        escalation_rel_shift=rel_shift,
        escalation_tolerance=escalation_tolerance,
        shift_mode=shift_mode,
        alerts=alerts,
    )


def run_drift_smoke_test() -> None:
    """Verify PSI stability on i.i.d. data and structured JSON alert emission under drift."""
    rng = np.random.default_rng(RANDOM_STATE)
    X_ref = rng.normal(loc=0.0, scale=1.0, size=(400, 8))
    y_ref = (X_ref[:, 2] + X_ref[:, 5] > 1.2).astype(int)

    # Undrifted incoming batch + stable escalation rate (within ±15%)
    X_clean = rng.normal(loc=0.02, scale=1.0, size=(300, 8))
    clean_report = evaluate_drift(
        X_ref,
        X_clean,
        baseline_escalation_rate=0.050,
        current_escalation_rate=0.054,  # +8.0% relative shift (<= 15%)
        y_ref=y_ref,
        psi_threshold=0.20,
        escalation_tolerance=0.15,
        emit_alerts=False,
    )
    assert len(clean_report.top_features) == TOP_K_FEATURES
    assert not clean_report.drift_detected, f"Unexpected drift on clean batch: {clean_report.to_json()}"

    # Drifted incoming batch (+1.8 sigma shift on top features + >15% escalation surge)
    X_drifted = X_clean.copy()
    X_drifted[:, 2] += 1.8
    drifted_report = evaluate_drift(
        X_ref,
        X_drifted,
        baseline_escalation_rate=0.050,
        current_escalation_rate=0.095,  # +90.0% relative shift (> 15%)
        y_ref=y_ref,
        psi_threshold=0.20,
        escalation_tolerance=0.15,
        emit_alerts=True,
    )
    assert drifted_report.drift_detected
    assert drifted_report.feature_drift_detected
    assert drifted_report.escalation_drift_detected
    alert_types = {a["alert_type"] for a in drifted_report.alerts}
    assert "FEATURE_PSI_DRIFT" in alert_types
    assert "STAGE2_ESCALATION_DRIFT" in alert_types
    parsed = json.loads(drifted_report.to_json())
    assert parsed["drift_detected"] is True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Monitor top-4 feature PSI and Stage-2 escalation rate drift."
    )
    parser.add_argument("--smoke-test", action="store_true", help="Run synthetic drift checks.")
    parser.add_argument("--train-samples", type=int, default=350)
    parser.add_argument("--test-samples", type=int, default=150)
    parser.add_argument("--low-band", type=float, default=0.20)
    parser.add_argument("--high-band", type=float, default=0.80)
    parser.add_argument("--psi-threshold", type=float, default=DEFAULT_PSI_THRESHOLD)
    parser.add_argument("--escalation-tolerance", type=float, default=DEFAULT_ESCALATION_TOLERANCE)
    parser.add_argument("--simulate-drift", action="store_true", help="Inject synthetic feature/routing shift.")
    args = parser.parse_args()

    if args.smoke_test:
        run_drift_smoke_test()
        print("Drift monitor smoke checks : PASSED (top-4 PSI, ±15% escalation check, JSON alerts)")
        return

    X, y, _ = load_fraud_dataset(data_path=DEFAULT_DATA_PATH, random_state=RANDOM_STATE)
    feature_names = list(X.columns)
    X_tr_full, X_te_full, y_tr_full, y_te_full, _ = prepare_stratified_splits(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    X_tr, y_tr = select_stratified_subset(
        X_tr_full,
        y_tr_full,
        args.train_samples,
        min_positives=max(4, int(round(0.06 * args.train_samples))),
        random_state=RANDOM_STATE,
    )
    X_te, _ = select_stratified_subset(
        X_te_full,
        y_te_full,
        args.test_samples,
        min_positives=max(2, int(round(0.06 * args.test_samples))),
        random_state=RANDOM_STATE + 1,
    )

    if args.simulate_drift:
        X_te = X_te.copy()
        X_te[:, [10, 12, 14, 17]] += 2.0

    stage1 = fit_calibrated_classical_stage1(X_tr, y_tr, random_state=RANDOM_STATE)
    p_tr = stage1.predict_proba(X_tr)[:, 1]
    p_te = stage1.predict_proba(X_te)[:, 1]
    base_esc = float(np.mean((p_tr >= args.low_band) & (p_tr <= args.high_band)))
    curr_esc = float(np.mean((p_te >= args.low_band) & (p_te <= args.high_band)))

    report = evaluate_drift(
        X_ref=X_tr,
        X_incoming=X_te,
        baseline_escalation_rate=base_esc,
        current_escalation_rate=curr_esc,
        y_ref=y_tr,
        feature_names=feature_names,
        psi_threshold=args.psi_threshold,
        escalation_tolerance=args.escalation_tolerance,
        emit_alerts=True,
    )
    print(report.to_json(indent=2))


if __name__ == "__main__":
    main()
