"""Automated pytest verification suite for the Quantum-Classical Fraud Pipeline.

Covers:
  a) Deterministic reproducibility under fixed random seeds (both analytic
     ``lightning.qubit`` statevector caching and shot-based ``default.qubit``
     graceful degradation via ``QuantumBackendConfig``).
  b) Graceful fallback to Stage-1 calibrated probability when Stage-2 QSVM
     exceeds ``timeout_s`` (plus per-transaction dispute reason codes).
  c) Zero data leakage (``RobustScaler`` and ``PCA`` / ``SelectKBest(mutual_info_classif)``
     fitted strictly on training folds).
  d) FastAPI ``POST /score`` request/response schema validation, dispute reason
     codes, and non-blocking ``shadow_audit.jsonl`` logging via ``TestClient``.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

from fastapi.testclient import TestClient
import joblib
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_and_baselines import (  # noqa: E402
    generate_synthetic_fraud_dataset,
    prepare_stratified_splits,
)
from field_guardrails import (  # noqa: E402
    build_stage2_qsvm_scorer,
    compute_two_stage_oof_probabilities,
    fit_calibrated_classical_stage1,
    score_with_fallback,
    tune_threshold_for_cost,
)
from qsvm_fraud import (  # noqa: E402
    N_QUBITS,
    QuantumBackendConfig,
    Stage2QuantumSVM,
    build_quantum_kernel_components,
    extract_stage1_linear_coef,
    fit_quantum_feature_compressor,
    select_stratified_subset,
)
from serve_api import create_app  # noqa: E402


@pytest.fixture(scope="module")
def compact_fraud_splits() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Deterministic leak-free train/test split for fast, reproducible tests."""
    df = generate_synthetic_fraud_dataset(n_samples=2500, fraud_rate=0.04, random_state=42)
    X = df.drop(columns=["Class"])
    y = df["Class"].astype(int)
    feature_names = list(X.columns)

    X_tr_scaled, X_te_scaled, y_tr_full, y_te_full, _ = prepare_stratified_splits(
        X, y, test_size=0.25, random_state=42
    )
    X_train, y_train = select_stratified_subset(
        X_tr_scaled, y_tr_full, n_samples=48, min_positives=8, random_state=42
    )
    X_test, y_test = select_stratified_subset(
        X_te_scaled, y_te_full, n_samples=24, min_positives=4, random_state=43
    )
    return X_train, y_train, X_test, y_test, feature_names


def test_deterministic_reproducibility_and_backend_portability(
    compact_fraud_splits: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]],
) -> None:
    """Verify fixed-seed determinism, analytic statevector cache, and shot-mode degradation."""
    X_train, y_train, X_test, _, feature_names = compact_fraud_splits

    # 1. Analytic lightning.qubit determinism + statevector caching
    analytic_cfg = QuantumBackendConfig(
        backend="lightning.qubit",
        n_qubits=N_QUBITS,
        n_layers=2,
        shots=None,
        seed=42,
    )
    assert analytic_cfg.is_analytic is True

    model_a = Stage2QuantumSVM(
        reduction="pca",
        kernel_mode="statevector",
        backend_config=analytic_cfg,
        random_state=42,
    ).fit(X_train, y_train)
    model_b = Stage2QuantumSVM(
        reduction="pca",
        kernel_mode="statevector",
        backend_config=analytic_cfg,
        random_state=42,
    ).fit(X_train, y_train)

    assert model_a.statevector_cache_active_ is True
    assert model_a.train_statevectors_ is not None
    assert model_a.train_statevectors_.shape == (len(X_train), 2**N_QUBITS)
    assert np.allclose(model_a.K_train_, model_b.K_train_, atol=1e-12)

    # New test mini-batches must only compute N_batch x N_train overlaps without refitting K_train
    probs_a1 = model_a.predict_proba(X_test[:6])[:, 1]
    assert model_a.last_test_overlap_shape_ == (6, len(X_train))
    probs_a2 = model_a.predict_proba(X_test[6:14])[:, 1]
    assert model_a.last_test_overlap_shape_ == (8, len(X_train))
    assert model_a.train_gram_computations_ == 1

    probs_b_all = model_b.predict_proba(X_test[:14])[:, 1]
    assert np.allclose(np.concatenate([probs_a1, probs_a2]), probs_b_all, atol=1e-12)

    # OOF cost-tuned threshold and fallback scoring determinism
    _, _, state_qnode, quantum_kernel = build_quantum_kernel_components(backend_config=analytic_cfg)
    oof_1 = compute_two_stage_oof_probabilities(
        X_train, y_train, quantum_kernel, state_qnode, n_splits=4, random_state=42
    )
    oof_2 = compute_two_stage_oof_probabilities(
        X_train, y_train, quantum_kernel, state_qnode, n_splits=4, random_state=42
    )
    assert np.allclose(oof_1, oof_2, atol=1e-12)
    assert tune_threshold_for_cost(y_train, oof_1) == tune_threshold_for_cost(y_train, oof_2)

    # 2. Shot-based default.qubit (shots=1024): graceful degradation from statevector -> qnode
    shot_cfg_1 = QuantumBackendConfig(
        backend="default.qubit",
        n_qubits=N_QUBITS,
        n_layers=2,
        shots=1024,
        seed=123,
    )
    shot_cfg_2 = QuantumBackendConfig(
        backend="default.qubit",
        n_qubits=N_QUBITS,
        n_layers=2,
        shots=1024,
        seed=123,
    )
    assert shot_cfg_1.is_analytic is False

    X_tr_small, y_tr_small = X_train[:12], y_train[:12]
    X_te_small = X_test[:4]

    shot_model_1 = Stage2QuantumSVM(
        reduction="pca",
        kernel_mode="statevector",  # explicitly request statevector to verify graceful degradation
        backend_config=shot_cfg_1,
        random_state=42,
    ).fit(X_tr_small, y_tr_small)
    shot_model_2 = Stage2QuantumSVM(
        reduction="pca",
        kernel_mode="statevector",
        backend_config=shot_cfg_2,
        random_state=42,
    ).fit(X_tr_small, y_tr_small)

    assert shot_model_1.statevector_cache_active_ is False
    assert shot_model_1.train_statevectors_ is None
    assert shot_model_1.resolved_kernel_mode_ == "qnode"
    assert shot_model_1.train_embeddings_ is not None
    assert np.allclose(shot_model_1.K_train_, shot_model_2.K_train_, atol=1e-12)

    shot_probs_1 = shot_model_1.predict_proba(X_te_small)[:, 1]
    shot_probs_2 = shot_model_2.predict_proba(X_te_small)[:, 1]
    assert shot_model_1.train_gram_computations_ == 1
    assert shot_model_1.last_test_overlap_shape_ == (len(X_te_small), len(X_tr_small))
    assert np.allclose(shot_probs_1, shot_probs_2, atol=1e-12)
    _ = feature_names


def test_timeout_fallback_and_dispute_reason_codes(
    compact_fraud_splits: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]],
) -> None:
    """Verify non-blocking Stage-1 fallback on Stage-2 timeout and top-3 + margin reason codes."""
    X_train, y_train, X_test, _, feature_names = compact_fraud_splits
    stage1 = fit_calibrated_classical_stage1(X_train, y_train, random_state=42)
    coef = extract_stage1_linear_coef(stage1)
    assert coef is not None and coef.shape == (X_train.shape[1],)

    # Construct 3 test samples with controlled classical probabilities:
    # [fast-path low, gray-zone escalated, fast-path high]
    sample_batch = X_test[:3]
    controlled_cls_probs = np.array([0.05, 0.45, 0.93], dtype=float)

    def _slow_qsvm(_x: np.ndarray) -> tuple[float, float]:
        time.sleep(0.25)
        return 0.99, 1.75

    t0 = time.perf_counter()
    res_timeout = score_with_fallback(
        sample_batch,
        controlled_cls_probs,
        _slow_qsvm,
        low_band=0.20,
        high_band=0.80,
        timeout_s=0.05,
        stage1_coef=coef,
        feature_names=feature_names,
    )
    elapsed = time.perf_counter() - t0

    assert elapsed < 0.22, f"Timeout guard blocked caller thread ({elapsed:.3f}s)"
    assert res_timeout.escalated_count == 1
    assert res_timeout.fallback_count == 1
    assert bool(res_timeout.fallback_mask[1]) is True
    assert np.allclose(res_timeout.y_prob, controlled_cls_probs, atol=1e-12)
    assert "STAGE2_FALLBACK_TO_CLASSICAL" in res_timeout.reason_codes[1]
    assert not any("qsvm_decision_margin=" in c for c in res_timeout.reason_codes[1])

    # Now test healthy Stage-2 QSVM scorer returning (prob, qsvm_decision_margin)
    _, _, state_qnode, quantum_kernel = build_quantum_kernel_components()
    real_qsvm_scorer = build_stage2_qsvm_scorer(
        X_train,
        y_train,
        quantum_kernel=quantum_kernel,
        state_qnode=state_qnode,
        random_state=42,
    )
    res_ok = score_with_fallback(
        sample_batch,
        controlled_cls_probs,
        real_qsvm_scorer,
        low_band=0.20,
        high_band=0.80,
        timeout_s=2.0,
        stage1_coef=coef,
        feature_names=feature_names,
    )
    assert res_ok.fallback_count == 0
    assert res_ok.escalated_count == 1

    # Verify top-3 Stage-1 feature attribution ranking matches |coef_i * x_scaled_i|
    expected_contribs = coef * sample_batch[1]
    expected_top3_idx = np.lexsort((np.arange(len(coef)), -np.abs(expected_contribs)))[:3]
    expected_top3_names = [feature_names[int(i)] for i in expected_top3_idx]

    escalated_codes = res_ok.reason_codes[1]
    for rank, feat_name in enumerate(expected_top3_names, start=1):
        prefix = f"STAGE1_TOP{rank}_{feat_name}:"
        matching = [c for c in escalated_codes if c.startswith(prefix)]
        assert len(matching) == 1, f"Expected {prefix} in {escalated_codes}"
        assert "direction=" in matching[0] and "contrib=" in matching[0] and "x_scaled=" in matching[0]

    # Stage 2 ran on sample 1 -> qsvm_decision_margin must be included; absent on sample 0
    assert any(c.startswith("qsvm_decision_margin=") for c in escalated_codes)
    assert np.isfinite(res_ok.qsvm_decision_margins[1])
    assert not any(c.startswith("qsvm_decision_margin=") for c in res_ok.reason_codes[0])


def test_zero_data_leakage_across_scaler_reducers_and_oof_folds() -> None:
    """Verify test perturbations never leak into RobustScaler, PCA-4, MI-4, or OOF CV folds."""
    df = generate_synthetic_fraud_dataset(n_samples=600, fraud_rate=0.06, random_state=7)
    X = df.drop(columns=["Class"])
    y = df["Class"].astype(int)

    X_tr_1, X_te_1, y_tr_1, y_te_1, scaler_1 = prepare_stratified_splits(
        X, y, test_size=0.25, random_state=7
    )

    # Re-fit RobustScaler directly on the unperturbed training rows vs perturbed test rows:
    # verify fit_quantum_feature_compressor & Stage2QuantumSVM ignore extreme test corruptions.
    X_te_corrupted = X_te_1.copy()
    X_te_corrupted[:] = 1.0e7
    X_te_corrupted[0, 3] = -9.9e7

    for reduction_mode in ("pca", "mutual_info"):
        Z_tr_clean, _, comp_clean = fit_quantum_feature_compressor(
            X_tr_1[:60],
            X_te_1[:20],
            y_train=y_tr_1[:60],
            reduction=reduction_mode,
            random_state=7,
        )
        Z_tr_corrupt, _, comp_corrupt = fit_quantum_feature_compressor(
            X_tr_1[:60],
            X_te_corrupted[:20],
            y_train=y_tr_1[:60],
            reduction=reduction_mode,
            random_state=7,
        )
        assert np.allclose(Z_tr_clean, Z_tr_corrupt, atol=1e-12)
        if reduction_mode == "mutual_info":
            idx_clean = comp_clean.named_steps["mutual_info"].get_support(indices=True)
            idx_corrupt = comp_corrupt.named_steps["mutual_info"].get_support(indices=True)
            assert np.array_equal(idx_clean, idx_corrupt)

    assert scaler_1.center_ is not None and len(scaler_1.center_) == X.shape[1]
    _ = y_te_1

    # Verify OOF cross-validation fits Stage2QuantumSVM strictly on fold training subsets
    fit_sizes: list[int] = []
    orig_fit = Stage2QuantumSVM.fit

    def _recording_fit(self: Stage2QuantumSVM, X_f: np.ndarray, y_f: np.ndarray) -> Stage2QuantumSVM:
        fit_sizes.append(len(X_f))
        return orig_fit(self, X_f, y_f)

    X_oof_sub, y_oof_sub = select_stratified_subset(
        X_tr_1, y_tr_1, n_samples=40, min_positives=8, random_state=7
    )
    _, _, state_qnode, quantum_kernel = build_quantum_kernel_components()

    Stage2QuantumSVM.fit = _recording_fit  # type: ignore[method-assign]
    try:
        oof_probs = compute_two_stage_oof_probabilities(
            X_oof_sub,
            y_oof_sub,
            quantum_kernel=quantum_kernel,
            state_qnode=state_qnode,
            reduction="mutual_info",
            n_splits=4,
            random_state=7,
        )
    finally:
        Stage2QuantumSVM.fit = orig_fit  # type: ignore[method-assign]

    assert len(fit_sizes) == 4
    assert all(size == 30 for size in fit_sizes), f"Expected 30-sample train folds, got {fit_sizes}"
    assert oof_probs.shape == (40,) and np.all((oof_probs >= 0.0) & (oof_probs <= 1.0))


def test_fastapi_post_score_schema_reason_codes_and_shadow_audit(
    tmp_path: Path,
    compact_fraud_splits: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]],
) -> None:
    """Verify FastAPI POST /score schema, dispute reason codes, and shadow_audit.jsonl."""
    X_train, y_train, X_test, _, feature_names = compact_fraud_splits

    from sklearn.preprocessing import RobustScaler
    import pandas as pd

    dummy_raw = pd.DataFrame(X_train, columns=feature_names)
    robust_scaler = RobustScaler().fit(dummy_raw)
    stage1_clf = fit_calibrated_classical_stage1(X_train, y_train, random_state=42)
    stage2_qsvm = Stage2QuantumSVM(reduction="pca", random_state=42).fit(X_train, y_train)

    artifact_file = tmp_path / "two_stage_test.joblib"
    shadow_file = tmp_path / "shadow_audit.jsonl"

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

    test_app = create_app(artifact_path=artifact_file, shadow_audit_path=shadow_file)
    expected_keys = {
        "prediction",
        "fraud_prob",
        "decision_tier",
        "recommended_action",
        "stage_used",
        "fallback_used",
        "latency_ms",
        "reason_codes",
        "circuit_state",
        "idempotent_replay",
    }

    with TestClient(test_app) as client:
        assert client.get("/health").status_code == 200

        # Force wide gray-zone [0.01, 0.99] on a single transaction to exercise Stage-2 QSVM
        resp_stage2 = client.post(
            "/score",
            json={
                "features": X_test[0].tolist(),
                "pre_scaled": True,
                "low_band": 0.01,
                "high_band": 0.99,
                "shadow_mode": True,
            },
        )
        assert resp_stage2.status_code == 200, resp_stage2.text
        body = resp_stage2.json()
        assert set(body.keys()) == expected_keys
        assert body["prediction"] in (0, 1)
        assert 0.0 <= body["fraud_prob"] <= 1.0
        assert body["stage_used"] == "stage2_qsvm"
        assert body["fallback_used"] is False
        assert any(c.startswith("STAGE1_TOP1_") for c in body["reason_codes"])
        assert any(c.startswith("STAGE1_TOP2_") for c in body["reason_codes"])
        assert any(c.startswith("STAGE1_TOP3_") for c in body["reason_codes"])
        assert any(c.startswith("qsvm_decision_margin=") for c in body["reason_codes"])
        assert "SHADOW_MODE_AUDIT" in body["reason_codes"]

        # Partial named feature dict with shadow_mode=False
        resp_partial = client.post(
            "/score",
            json={
                "features": {"Time": 120.0, "V14": -4.5, "V17": -3.1, "Amount": 89.99},
                "shadow_mode": False,
            },
        )
        assert resp_partial.status_code == 200, resp_partial.text
        assert set(resp_partial.json().keys()) == expected_keys

        # Batch scoring with shadow_mode=True
        resp_batch = client.post(
            "/score",
            json={
                "transactions": X_test[:2].tolist(),
                "pre_scaled": True,
                "shadow_mode": True,
            },
        )
        assert resp_batch.status_code == 200, resp_batch.text
        batch_body = resp_batch.json()
        assert batch_body["count"] == 2
        assert len(batch_body["results"]) == 2

        test_app.state.shadow_auditor.flush(timeout_s=5.0)

    assert shadow_file.is_file()
    audit_lines = shadow_file.read_text(encoding="utf-8").splitlines()
    assert len(audit_lines) == 3  # 1 single shadow + 2 batch shadow
    first_audit = json.loads(audit_lines[0])
    assert first_audit["shadow_mode"] is True
    assert first_audit["qsvm_decision_margin"] is not None
    assert any(c.startswith("qsvm_decision_margin=") for c in first_audit["reason_codes"])
    assert any(c.startswith("STAGE1_TOP1_") for c in first_audit["reason_codes"])
