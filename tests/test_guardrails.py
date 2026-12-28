"""Focused pytest unit tests for production resilience guardrails.

Covers:
  (a) Half-Open CircuitBreaker (CLOSED -> OPEN after 3 consecutive failures,
      immediate Stage-1 fast-path fallback without sleeping timeout_s=2.0,
      cooldown transition OPEN -> HALF_OPEN, re-opening on failed probe, and
      HALF_OPEN -> CLOSED recovery on healthy probe + logged state transitions).
  (b) IdempotencyStore in POST /score returning cached decisions with
      ``"idempotent_replay": true`` without re-running Stage-1/Stage-2 models
      or appending duplicate rows to ``shadow_audit.jsonl`` (plus TTL expiry).
  (c) Strict HTTP 422 validation rejecting NaN/inf/-inf, missing/wrong-length
      feature vectors, negative Amount values, and forbidden raw card/PII keys
      (card_number, pan, cvv, ssn, email, phone) before scoring or logging.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
import time
from typing import Any

from fastapi.testclient import TestClient
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import RobustScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_and_baselines import (  # noqa: E402
    generate_synthetic_fraud_dataset,
    prepare_stratified_splits,
)
from field_guardrails import (  # noqa: E402
    CircuitBreaker,
    fit_calibrated_classical_stage1,
    score_with_fallback,
)
from qsvm_fraud import (  # noqa: E402
    N_QUBITS,
    Stage2QuantumSVM,
    select_stratified_subset,
)
from serve_api import (  # noqa: E402
    DEFAULT_EXAMPLE_FEATURES,
    IdempotencyStore,
    create_app,
)


class FakeClock:
    """Deterministic controllable monotonic clock for circuit-breaker and TTL tests."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


@pytest.fixture(scope="module")
def serialized_test_artifact(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, np.ndarray]:
    """Build a compact serialized Two-Stage artifact bundle once for fast API tests."""
    df = generate_synthetic_fraud_dataset(n_samples=1200, fraud_rate=0.05, random_state=42)
    X = df.drop(columns=["Class"])
    y = df["Class"].astype(int)
    feature_names = list(X.columns)

    X_tr_scaled, X_te_scaled, y_tr_full, y_te_full, _ = prepare_stratified_splits(
        X, y, test_size=0.25, random_state=42
    )
    X_train, y_train = select_stratified_subset(
        X_tr_scaled, y_tr_full, n_samples=44, min_positives=8, random_state=42
    )
    X_test, _ = select_stratified_subset(
        X_te_scaled, y_te_full, n_samples=16, min_positives=3, random_state=43
    )

    robust_scaler = RobustScaler().fit(pd.DataFrame(X.iloc[:200], columns=feature_names))
    stage1_clf = fit_calibrated_classical_stage1(X_train, y_train, random_state=42)
    stage2_qsvm = Stage2QuantumSVM(reduction="pca", random_state=42).fit(X_train, y_train)

    artifact_dir = tmp_path_factory.mktemp("guardrail_artifacts")
    artifact_file = artifact_dir / "two_stage_guardrail_test.joblib"
    q75, q25 = np.percentile(X_train, [75, 25], axis=0)

    joblib.dump(
        {
            "robust_scaler": robust_scaler,
            "stage1_clf": stage1_clf,
            "compressor": stage2_qsvm.compressor_,
            "train_embeddings": stage2_qsvm.train_embeddings_,
            "train_statevectors": stage2_qsvm.train_statevectors_,
            "K_train": stage2_qsvm.K_train_,
            "svc": stage2_qsvm.svc_,
            "resolved_kernel_mode": stage2_qsvm.resolved_kernel_mode_,
            "pca_explained_variance": stage2_qsvm.pca_explained_variance_,
            "selected_feature_indices": stage2_qsvm.selected_feature_indices_,
            "tuned_threshold": 0.18,
            "low_band": 0.20,
            "high_band": 0.80,
            "timeout_s": 2.0,
            "reduction": "pca",
            "n_qubits": N_QUBITS,
            "n_layers": 2,
            "device_name": "lightning.qubit",
            "feature_names": feature_names,
            "ref_medians": np.median(X_train, axis=0),
            "ref_iqrs": np.maximum(q75 - q25, 1e-6),
            "top_mi_indices": [10, 12, 14, 17],
        },
        artifact_file,
    )
    return artifact_file, X_test


def test_circuit_breaker_open_fast_fallback_and_half_open_recovery(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """(a) Verify CLOSED -> OPEN after 3 failures, zero-wait OPEN fallback, and HALF_OPEN -> CLOSED."""
    clock = FakeClock()
    breaker = CircuitBreaker(failure_threshold=3, cooldown_s=30.0, clock=clock)
    assert breaker.state == CircuitBreaker.CLOSED

    X_gray = np.ones((1, 4), dtype=float)
    cls_prob = np.array([0.42], dtype=float)
    qsvm_invocations = 0
    should_fail = True
    sleep_if_called_s = 0.0

    def _controlled_qsvm(_x: np.ndarray) -> tuple[float, float]:
        nonlocal qsvm_invocations
        qsvm_invocations += 1
        if sleep_if_called_s > 0.0:
            time.sleep(sleep_if_called_s)
        if should_fail:
            raise RuntimeError("Simulated Stage-2 QPU transport error")
        return 0.88, 1.15

    caplog.set_level(logging.INFO, logger="field_guardrails")

    # 3 consecutive gray-zone failures must trip CLOSED -> OPEN on the 3rd failure.
    for attempt in range(1, 4):
        res = score_with_fallback(
            X_gray,
            cls_prob,
            _controlled_qsvm,
            low_band=0.20,
            high_band=0.80,
            timeout_s=2.0,
            circuit_breaker=breaker,
        )
        assert res.fallback_count == 1
        assert np.isclose(res.y_prob[0], 0.42)
        expected_state = CircuitBreaker.CLOSED if attempt < 3 else CircuitBreaker.OPEN
        assert breaker.state == expected_state
        assert res.circuit_state == expected_state
        assert res.circuit_states == [expected_state]

    assert qsvm_invocations == 3

    # While OPEN (before 30.0s cooldown), configure Stage 2 to sleep 2.5s if called.
    # CircuitBreaker MUST short-circuit immediately without calling Stage 2 or waiting timeout_s=2.0.
    clock.advance(10.0)
    sleep_if_called_s = 2.5
    t0 = time.perf_counter()
    res_open = score_with_fallback(
        X_gray,
        cls_prob,
        _controlled_qsvm,
        low_band=0.20,
        high_band=0.80,
        timeout_s=2.0,
        circuit_breaker=breaker,
    )
    elapsed_open = time.perf_counter() - t0

    assert elapsed_open < 0.05, f"OPEN circuit should fast-fail immediately; took {elapsed_open:.3f}s"
    assert qsvm_invocations == 3, "OPEN circuit must not invoke Stage-2 QSVM scorer"
    assert res_open.fallback_count == 1
    assert res_open.circuit_state == CircuitBreaker.OPEN
    assert "CIRCUIT_BREAKER_OPEN_FAST_FALLBACK" in res_open.reason_codes[0]
    assert np.isclose(res_open.y_prob[0], 0.42)

    # Advance past 30.0s cooldown -> HALF_OPEN. First test a failing probe -> re-opens for 30.0s!
    sleep_if_called_s = 0.0
    clock.advance(20.5)  # total 30.5s since opened
    assert breaker.state == CircuitBreaker.HALF_OPEN

    res_failed_probe = score_with_fallback(
        X_gray,
        cls_prob,
        _controlled_qsvm,
        low_band=0.20,
        high_band=0.80,
        timeout_s=2.0,
        circuit_breaker=breaker,
    )
    assert qsvm_invocations == 4
    assert res_failed_probe.fallback_count == 1
    assert breaker.state == CircuitBreaker.OPEN
    assert res_failed_probe.circuit_state == CircuitBreaker.OPEN

    # Advance another 30.0s -> HALF_OPEN; now Stage 2 recovers -> resets HALF_OPEN -> CLOSED!
    clock.advance(30.1)
    assert breaker.state == CircuitBreaker.HALF_OPEN
    should_fail = False

    res_recovered = score_with_fallback(
        X_gray,
        cls_prob,
        _controlled_qsvm,
        low_band=0.20,
        high_band=0.80,
        timeout_s=2.0,
        circuit_breaker=breaker,
    )
    assert qsvm_invocations == 5
    assert res_recovered.fallback_count == 0
    assert breaker.state == CircuitBreaker.CLOSED
    assert res_recovered.circuit_state == CircuitBreaker.CLOSED
    assert np.isclose(res_recovered.y_prob[0], 0.5 * 0.42 + 0.5 * 0.88)

    transition_pairs = [(src, dst) for src, dst, _ in breaker.transitions]
    assert (CircuitBreaker.CLOSED, CircuitBreaker.OPEN) in transition_pairs
    assert (CircuitBreaker.OPEN, CircuitBreaker.HALF_OPEN) in transition_pairs
    assert (CircuitBreaker.HALF_OPEN, CircuitBreaker.OPEN) in transition_pairs
    assert (CircuitBreaker.HALF_OPEN, CircuitBreaker.CLOSED) in transition_pairs
    assert any("CircuitBreaker state transition" in rec.message for rec in caplog.records)


def test_idempotent_replay_returns_cached_decision_without_double_logging(
    tmp_path: Path,
    serialized_test_artifact: tuple[Path, np.ndarray],
) -> None:
    """(b) Verify transaction_id TTL replay avoids model re-execution and duplicate shadow rows."""
    artifact_file, X_test = serialized_test_artifact
    shadow_file = tmp_path / "shadow_idem.jsonl"
    clock = FakeClock()
    idem_store = IdempotencyStore(ttl_s=300.0, max_entries=10_000, clock=clock)
    breaker = CircuitBreaker(failure_threshold=3, cooldown_s=30.0, clock=clock)

    app = create_app(
        artifact_path=artifact_file,
        shadow_audit_path=shadow_file,
        circuit_breaker=breaker,
        idempotency_store=idem_store,
    )

    with TestClient(app) as client:
        bundle = app.state.bundle
        orig_qsvm = bundle.qsvm_scorer
        qsvm_call_count = 0

        def _counting_qsvm(x_row: np.ndarray) -> tuple[float, float]:
            nonlocal qsvm_call_count
            qsvm_call_count += 1
            return orig_qsvm(x_row)

        bundle.qsvm_scorer = _counting_qsvm

        req_body: dict[str, Any] = {
            "transaction_id": "tx-idem-2026-99",
            "features": X_test[0].tolist(),
            "pre_scaled": True,
            "low_band": 0.00,
            "high_band": 1.00,
            "shadow_mode": True,
        }

        # 1st submission: executes Stage 1 + Stage 2, caches response, logs 1 shadow audit row
        r1 = client.post("/score", json=req_body)
        assert r1.status_code == 200, r1.text
        b1 = r1.json()
        assert b1["idempotent_replay"] is False
        assert b1["circuit_state"] == CircuitBreaker.CLOSED
        assert qsvm_call_count == 1
        app.state.shadow_auditor.flush(timeout_s=5.0)
        assert len(shadow_file.read_text(encoding="utf-8").splitlines()) == 1

        # 2nd submission before TTL expiry (t + 120s < 300s): immediate cached replay!
        clock.advance(120.0)
        r2 = client.post("/score", json=req_body)
        assert r2.status_code == 200, r2.text
        b2 = r2.json()
        assert b2["idempotent_replay"] is True
        assert qsvm_call_count == 1, "Idempotent replay must not re-run Stage-2 QSVM"

        for key in (
            "prediction",
            "fraud_prob",
            "stage_used",
            "fallback_used",
            "latency_ms",
            "reason_codes",
            "circuit_state",
        ):
            assert b2[key] == b1[key]

        app.state.shadow_auditor.flush(timeout_s=5.0)
        assert len(shadow_file.read_text(encoding="utf-8").splitlines()) == 1, (
            "Idempotent replay must not append duplicate rows to shadow_audit.jsonl"
        )

        # Advance past 300.0s TTL -> cache expires, re-scores fresh and appends 2nd audit row
        clock.advance(185.0)
        r3 = client.post("/score", json=req_body)
        assert r3.status_code == 200, r3.text
        assert r3.json()["idempotent_replay"] is False
        assert qsvm_call_count == 2
        app.state.shadow_auditor.flush(timeout_s=5.0)
        assert len(shadow_file.read_text(encoding="utf-8").splitlines()) == 2


def test_strict_input_validation_and_pii_guard_reject_with_422(
    tmp_path: Path,
    serialized_test_artifact: tuple[Path, np.ndarray],
) -> None:
    """(c) Verify HTTP 422 on NaN/inf, bad vector lengths, negative Amount, and PII keys."""
    artifact_file, _ = serialized_test_artifact
    shadow_file = tmp_path / "shadow_validation.jsonl"
    app = create_app(artifact_path=artifact_file, shadow_audit_path=shadow_file)

    with TestClient(app) as client:
        bundle = app.state.bundle
        orig_qsvm = bundle.qsvm_scorer
        scored_calls = 0

        def _spy_qsvm(x_row: np.ndarray) -> tuple[float, float]:
            nonlocal scored_calls
            scored_calls += 1
            return orig_qsvm(x_row)

        bundle.qsvm_scorer = _spy_qsvm

        # 1. NaN, Infinity, -Infinity in raw JSON vectors & dicts
        nan_vec_raw = (
            '{"features": [NaN, '
            + ", ".join(str(x) for x in DEFAULT_EXAMPLE_FEATURES[1:])
            + '], "shadow_mode": true}'
        )
        inf_vec_raw = (
            '{"features": [Infinity, '
            + ", ".join(str(x) for x in DEFAULT_EXAMPLE_FEATURES[1:])
            + '], "shadow_mode": true}'
        )
        ninf_dict_raw = '{"features": {"Time": 100.0, "V14": -Infinity, "Amount": 25.0}, "shadow_mode": true}'

        for raw_payload in (nan_vec_raw, inf_vec_raw, ninf_dict_raw):
            resp = client.post(
                "/score",
                content=raw_payload,
                headers={"Content-Type": "application/json"},
            )
            assert resp.status_code == 422, f"Expected 422 for {raw_payload[:50]}: {resp.text}"

        # String representations "NaN" / "inf" / "-inf" must also be rejected with 422
        for bad_str in ("NaN", "inf", "-inf"):
            bad_vec = list(DEFAULT_EXAMPLE_FEATURES)
            bad_vec[3] = bad_str  # type: ignore[call-overload]
            resp_s = client.post("/score", json={"features": bad_vec, "shadow_mode": True})
            assert resp_s.status_code == 422, resp_s.text

        # 2. Missing / empty / wrong-length feature vectors
        for invalid_body in (
            {"shadow_mode": True},
            {"features": [], "shadow_mode": True},
            {"features": [0.1, 0.2, 0.3, 0.4], "shadow_mode": True},
            {"features": [0.0] * 28, "shadow_mode": True},
            {"features": [0.0] * 29, "shadow_mode": True},
            {"features": [0.0] * 31, "shadow_mode": True},
        ):
            resp_len = client.post("/score", json=invalid_body)
            assert resp_len.status_code == 422, f"Expected 422 for {invalid_body}: {resp_len.text}"

        # 3. Negative Amount values (both positional vector index 29 and named feature dict)
        neg_amt_vec = list(DEFAULT_EXAMPLE_FEATURES)
        neg_amt_vec[-1] = -15.75
        assert client.post("/score", json={"features": neg_amt_vec}).status_code == 422
        assert (
            client.post(
                "/score",
                json={"features": {"Time": 50.0, "V14": -2.1, "Amount": -0.01}},
            ).status_code
            == 422
        )

        # 4. Explicit PII / raw card keys rejected BEFORE scoring or shadow logging
        for pii_key, pii_val in (
            ("card_number", "4111222233334444"),
            ("pan", "4111222233334444"),
            ("cvv", "999"),
            ("ssn", "123-45-6789"),
            ("email", "alice@example.com"),
            ("phone", "+1-555-0100"),
        ):
            # Top-level PII alongside otherwise valid 30-float features
            r_top = client.post(
                "/score",
                json={
                    "features": DEFAULT_EXAMPLE_FEATURES,
                    pii_key: pii_val,
                    "shadow_mode": True,
                },
            )
            assert r_top.status_code == 422, f"Top-level PII key '{pii_key}' was not rejected!"

            # Nested PII inside feature dict
            r_nested = client.post(
                "/score",
                json={
                    "features": {"Time": 100.0, "Amount": 42.0, pii_key: pii_val},
                    "shadow_mode": True,
                },
            )
            assert r_nested.status_code == 422, f"Nested PII key '{pii_key}' was not rejected!"

        app.state.shadow_auditor.flush(timeout_s=5.0)
        assert scored_calls == 0
        assert not shadow_file.exists() or shadow_file.read_text(encoding="utf-8") == ""
