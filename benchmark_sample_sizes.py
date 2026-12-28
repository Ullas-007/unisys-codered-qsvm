"""Multi-scale sample and test size benchmark suite for Unisys Challenge 07 (QSVM).

Evaluates and compares all 7 fraud detection models across three complementary regimes:
  1. Sweep A (Joint Train/Test Scaling on standard 25k pool):
       (60, 30), (100, 50), (200, 100), (350, 150), (600, 250), (1000, 500), (1400, 700)
  2. Sweep B (Fixed 350 Train, Test Size Scaling 50 -> Full 5,000 Test Split + 20k Classical Ref):
       (350, 50), (350, 150), (350, 500), (350, 1500), (350, 5000) + full (20000, 5000) classical
  3. Sweep C (Constant 6% Prevalence Scaling on 100k Synthetic Pool without positive saturation):
       (100, 50), (350, 150), (700, 300), (1200, 500)

Exports:
  - sample_size_comparison.csv
  - sample_size_comparison.png
  - test_size_and_prevalence_comparison.png
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from data_and_baselines import (
    DEFAULT_DATA_PATH,
    RANDOM_STATE,
    evaluate_model,
    generate_synthetic_fraud_dataset,
    load_fraud_dataset,
    prepare_stratified_splits,
)
from field_guardrails import run_guardrailed_two_stage
from qsvm_fraud import (
    N_QUBITS,
    VALID_REDUCTION_MODES,
    QuantumBackendConfig,
    Stage2QuantumSVM,
    _evaluate_two_stage_for_reduction,
    build_quantum_kernel_components,
    fit_classical_prefilter_and_band,
    select_stratified_subset,
)

OUTPUT_DIR = Path(__file__).resolve().parent


def _evaluate_split_suite(
    sweep_name: str,
    X_train_full: np.ndarray,
    y_train_full: np.ndarray,
    X_test_full: np.ndarray,
    y_test_full: np.ndarray,
    feature_names: list[str],
    train_samples: int,
    test_samples: int,
    quantum_kernel: Any,
    state_qnode: Any,
    backend_cfg: QuantumBackendConfig,
    fn_cost: float = 10.0,
    fp_cost: float = 1.0,
    random_state: int = RANDOM_STATE,
) -> list[dict[str, Any]]:
    """Run all 7 models on a deterministic (train_samples, test_samples) split."""
    min_tr_pos = max(4, int(round(0.06 * train_samples)))
    min_te_pos = max(2, int(round(0.06 * test_samples)))

    X_tr, y_tr = select_stratified_subset(
        X_train_full,
        y_train_full,
        n_samples=train_samples,
        min_positives=min_tr_pos,
        random_state=random_state,
    )
    X_te, y_te = select_stratified_subset(
        X_test_full,
        y_test_full,
        n_samples=test_samples,
        min_positives=min_te_pos,
        random_state=random_state + 1,
    )

    n_tr = len(y_tr)
    n_te = len(y_te)
    tr_fraud = int(np.sum(y_tr == 1))
    te_fraud = int(np.sum(y_te == 1))
    tr_prev = 100.0 * tr_fraud / float(n_tr)
    te_prev = 100.0 * te_fraud / float(n_te)

    rows: list[dict[str, Any]] = []

    def _make_row(
        model_label: str,
        metrics: Any,
        runtime_s: float,
        threshold: float = 0.50,
        esc_rate: float | None = None,
        fb_count: int | None = None,
        p95_ms: float | None = None,
    ) -> dict[str, Any]:
        cost = float(fn_cost * metrics.fn + fp_cost * metrics.fp)
        cost_per_100 = 100.0 * cost / float(n_te)
        return {
            "Sweep": sweep_name,
            "Train_Samples": n_tr,
            "Train_Fraud": tr_fraud,
            "Train_Fraud_Pct": round(tr_prev, 3),
            "Test_Samples": n_te,
            "Test_Fraud": te_fraud,
            "Test_Fraud_Pct": round(te_prev, 3),
            "Total_Samples": n_tr + n_te,
            "Model": model_label,
            "Threshold": round(float(threshold), 4),
            "TP": metrics.tp,
            "TN": metrics.tn,
            "FP": metrics.fp,
            "FN": metrics.fn,
            "Precision": round(metrics.precision, 4),
            "Recall": round(metrics.recall, 4),
            "F1": round(metrics.f1, 4),
            "ROC_AUC": round(metrics.roc_auc, 4),
            "PR_AUC": round(metrics.pr_auc, 4),
            "Expected_Cost": round(cost, 2),
            "Cost_Per_100_Tx": round(cost_per_100, 3),
            "Escalation_Rate": round(esc_rate, 4) if esc_rate is not None else np.nan,
            "Fallback_Count": fb_count if fb_count is not None else np.nan,
            "P95_Latency_ms": round(p95_ms, 4) if p95_ms is not None else np.nan,
            "Runtime_s": round(runtime_s, 4),
        }

    # 1 & 2: Classical baselines
    classical_specs = [
        (
            "Logistic Regression",
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state),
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
    for name, clf in classical_specs:
        t0 = time.perf_counter()
        clf.fit(X_tr, y_tr)
        y_pred = clf.predict(X_te)
        y_prob = clf.predict_proba(X_te)[:, 1]
        rt = time.perf_counter() - t0
        rows.append(_make_row(name, evaluate_model(name, y_te, y_pred, y_prob), rt, 0.50))

    # 3: Standalone 4-qubit QSVM (PCA-4)
    t_q = time.perf_counter()
    qsvm_standalone = Stage2QuantumSVM(
        reduction="pca",
        kernel_mode="statevector",
        backend_config=backend_cfg,
        random_state=random_state,
        quantum_kernel=quantum_kernel,
        state_qnode=state_qnode,
    ).fit(X_tr, y_tr)
    K_te = qsvm_standalone.compute_test_kernel(X_te)
    assert qsvm_standalone.svc_ is not None
    y_pred_q = qsvm_standalone.svc_.predict(K_te)
    y_prob_q = qsvm_standalone.svc_.predict_proba(K_te)[:, 1]
    rt_q = time.perf_counter() - t_q
    rows.append(
        _make_row(
            "QSVM (4-qubit ZZ, PCA-4)",
            evaluate_model("QSVM (4-qubit ZZ, PCA-4)", y_te, y_pred_q, y_prob_q),
            rt_q,
            0.50,
        )
    )

    # 4 & 5: Two-Stage (Pre-Filter + QSVM) for PCA-4 and Mutual-Info-4
    t_pre = time.perf_counter()
    prefilter, low_th, high_th = fit_classical_prefilter_and_band(
        X_tr, y_tr, random_state=random_state
    )
    p_te_pre = prefilter.predict_proba(X_te)[:, 1]
    routed_mask = (p_te_pre >= low_th) & (p_te_pre <= high_th)
    pre_elapsed = time.perf_counter() - t_pre
    pre_esc_rate = float(np.mean(routed_mask))

    for red_mode in VALID_REDUCTION_MODES:
        comp_entry, _, _ = _evaluate_two_stage_for_reduction(
            reduction_mode=red_mode,
            X_train_sub=X_tr,
            y_train_sub=y_tr,
            X_test_sub=X_te,
            y_test_sub=y_te,
            p_test_pre=p_te_pre,
            routed_mask=routed_mask,
            prefilter_elapsed=pre_elapsed,
            feature_names=feature_names,
            backend_config=backend_cfg,
            kernel_mode="statevector",
            quantum_kernel=quantum_kernel,
            state_qnode=state_qnode,
            random_state=random_state,
        )
        label = f"Two-Stage (Pre-Filter + QSVM, {comp_entry.label})"
        rows.append(
            _make_row(
                label,
                comp_entry.metrics,
                comp_entry.runtime_s,
                0.50,
                esc_rate=pre_esc_rate,
            )
        )

    # 6 & 7: Two-Stage Guardrailed (Default 0.50 & Cost-Tuned t*)
    guardrail = run_guardrailed_two_stage(
        X_train=X_tr,
        y_train=y_tr,
        X_test=X_te,
        y_test=y_te,
        fn_cost=fn_cost,
        fp_cost=fp_cost,
        low_band=0.20,
        high_band=0.80,
        timeout_s=2.0,
        reduction="pca",
        random_state=random_state,
    )
    rows.append(
        _make_row(
            "Two-Stage Guardrailed (Default 0.50)",
            guardrail.default_metrics,
            guardrail.runtime_s,
            0.50,
            esc_rate=guardrail.escalation_rate,
            fb_count=guardrail.fallback_count,
            p95_ms=guardrail.p95_latency_ms,
        )
    )
    rows.append(
        _make_row(
            "Two-Stage Guardrailed (Cost-Tuned)",
            guardrail.tuned_metrics,
            guardrail.runtime_s,
            guardrail.tuned_threshold,
            esc_rate=guardrail.escalation_rate,
            fb_count=guardrail.fallback_count,
            p95_ms=guardrail.p95_latency_ms,
        )
    )

    return rows


def _evaluate_full_classical_reference(
    X_train_full: np.ndarray,
    y_train_full: np.ndarray,
    X_test_full: np.ndarray,
    y_test_full: np.ndarray,
    fn_cost: float = 10.0,
    fp_cost: float = 1.0,
    random_state: int = RANDOM_STATE,
) -> list[dict[str, Any]]:
    """Run Logistic Regression and Random Forest on the full 20,000 / 5,000 split."""
    n_tr, n_te = len(y_train_full), len(y_test_full)
    tr_fraud = int(np.sum(y_train_full == 1))
    te_fraud = int(np.sum(y_test_full == 1))
    rows: list[dict[str, Any]] = []

    for name, clf in [
        (
            "Logistic Regression (Full 20k Train)",
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state),
        ),
        (
            "Random Forest (Full 20k Train)",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=6,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
    ]:
        t0 = time.perf_counter()
        clf.fit(X_train_full, y_train_full)
        y_pred = clf.predict(X_test_full)
        y_prob = clf.predict_proba(X_test_full)[:, 1]
        rt = time.perf_counter() - t0
        m = evaluate_model(name, y_test_full, y_pred, y_prob)
        cost = float(fn_cost * m.fn + fp_cost * m.fp)
        rows.append(
            {
                "Sweep": "Full_20k_Classical_Ref",
                "Train_Samples": n_tr,
                "Train_Fraud": tr_fraud,
                "Train_Fraud_Pct": round(100.0 * tr_fraud / float(n_tr), 3),
                "Test_Samples": n_te,
                "Test_Fraud": te_fraud,
                "Test_Fraud_Pct": round(100.0 * te_fraud / float(n_te), 3),
                "Total_Samples": n_tr + n_te,
                "Model": name,
                "Threshold": 0.50,
                "TP": m.tp,
                "TN": m.tn,
                "FP": m.fp,
                "FN": m.fn,
                "Precision": round(m.precision, 4),
                "Recall": round(m.recall, 4),
                "F1": round(m.f1, 4),
                "ROC_AUC": round(m.roc_auc, 4),
                "PR_AUC": round(m.pr_auc, 4),
                "Expected_Cost": round(cost, 2),
                "Cost_Per_100_Tx": round(100.0 * cost / float(n_te), 3),
                "Escalation_Rate": np.nan,
                "Fallback_Count": np.nan,
                "P95_Latency_ms": np.nan,
                "Runtime_s": round(rt, 4),
            }
        )
    return rows


def plot_sweep_a_charts(df: pd.DataFrame, out_path: Path) -> None:
    """Plot 2x2 comparison across Sweep A joint (train, test) sample sizes."""
    sub = df[df["Sweep"] == "SweepA_Joint_25kPool"].copy()
    models_to_plot = [
        ("Logistic Regression", "#1f77b4", "-o"),
        ("Random Forest", "#2ca02c", "-s"),
        ("QSVM (4-qubit ZZ, PCA-4)", "#d62728", "--^"),
        ("Two-Stage (Pre-Filter + QSVM, PCA-4)", "#9467bd", "-D"),
        ("Two-Stage (Pre-Filter + QSVM, Mutual-Info-4)", "#17becf", ":v"),
        ("Two-Stage Guardrailed (Cost-Tuned)", "#ff7f0e", "-*"),
    ]

    splits = (
        sub[["Train_Samples", "Test_Samples", "Total_Samples"]]
        .drop_duplicates()
        .sort_values("Total_Samples")
    )
    x_labels = [f"{r.Train_Samples}/{r.Test_Samples}" for r in splits.itertuples()]
    x_pos = np.arange(len(x_labels))

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=150)
    ax_pr, ax_f1, ax_cost, ax_rt = axes.ravel()

    for m_name, color, style in models_to_plot:
        m_df = sub[sub["Model"] == m_name].sort_values("Total_Samples")
        lw = 2.6 if "Cost-Tuned" in m_name else 1.9
        ms = 8 if "Cost-Tuned" in m_name else 5.5
        ax_pr.plot(x_pos, m_df["PR_AUC"], style, color=color, lw=lw, ms=ms, label=m_name)
        ax_f1.plot(x_pos, m_df["F1"], style, color=color, lw=lw, ms=ms, label=m_name)
        ax_cost.plot(
            x_pos, m_df["Cost_Per_100_Tx"], style, color=color, lw=lw, ms=ms, label=m_name
        )
        ax_rt.plot(
            x_pos,
            np.maximum(m_df["Runtime_s"], 1e-3),
            style,
            color=color,
            lw=lw,
            ms=ms,
            label=m_name,
        )

    ax_pr.set_title("PR-AUC vs. Train/Test Split Size (25k Synthetic Pool)", fontweight="bold")
    ax_pr.set_ylabel("PR-AUC")
    ax_pr.set_ylim(-0.02, 1.03)

    ax_f1.set_title("F1 Score vs. Train/Test Split Size", fontweight="bold")
    ax_f1.set_ylabel("F1 Score")
    ax_f1.set_ylim(-0.02, 1.03)

    ax_cost.set_title("Normalized Misclassification Cost (per 100 Test Tx) ↓", fontweight="bold")
    ax_cost.set_ylabel("Cost per 100 Test Tx (10·FN + FP)")

    ax_rt.set_title("End-to-End Fit + Score Runtime (s, log scale)", fontweight="bold")
    ax_rt.set_ylabel("Runtime (seconds)")
    ax_rt.set_yscale("log")

    for ax in axes.ravel():
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels, rotation=20)
        ax.set_xlabel("Train / Test Samples")
        ax.grid(True, linestyle=":", alpha=0.6)

    handles, labels = ax_pr.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=True,
        fontsize=9.5,
        bbox_to_anchor=(0.5, 1.02),
    )
    fig.suptitle(
        "Unisys Challenge 07 — Multi-Size QSVM & Two-Stage Hybrid Benchmark (Sweep A)",
        fontsize=13.5,
        fontweight="bold",
        y=1.06,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_sweep_b_and_c_charts(df: pd.DataFrame, out_path: Path) -> None:
    """Plot Sweep B (test size scaling to 5,000) and Sweep C (constant 6% prevalence 100k pool)."""
    models_to_plot = [
        ("Logistic Regression", "#1f77b4", "-o"),
        ("Random Forest", "#2ca02c", "-s"),
        ("QSVM (4-qubit ZZ, PCA-4)", "#d62728", "--^"),
        ("Two-Stage (Pre-Filter + QSVM, PCA-4)", "#9467bd", "-D"),
        ("Two-Stage Guardrailed (Cost-Tuned)", "#ff7f0e", "-*"),
    ]

    fig, (ax_b, ax_c) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)

    # Left: Sweep B (Fixed 350 Train, Varying Test Size 50 -> 5000)
    sub_b = df[df["Sweep"] == "SweepB_FixedTrain350_TestScaling"].copy()
    splits_b = (
        sub_b[["Test_Samples", "Test_Fraud_Pct"]]
        .drop_duplicates()
        .sort_values("Test_Samples")
    )
    xb_labels = [f"{r.Test_Samples}\n({r.Test_Fraud_Pct:.2f}%)" for r in splits_b.itertuples()]
    xb_pos = np.arange(len(xb_labels))

    for m_name, color, style in models_to_plot:
        m_df = sub_b[sub_b["Model"] == m_name].sort_values("Test_Samples")
        lw = 2.5 if "Cost-Tuned" in m_name else 1.8
        ax_b.plot(xb_pos, m_df["PR_AUC"], style, color=color, lw=lw, label=m_name)

    # Overlay full 20k classical references at test=5000
    ref_df = df[df["Sweep"] == "Full_20k_Classical_Ref"]
    if not ref_df.empty:
        lr_20k = ref_df[ref_df["Model"].str.contains("Logistic")]["PR_AUC"].iloc[0]
        rf_20k = ref_df[ref_df["Model"].str.contains("Random Forest")]["PR_AUC"].iloc[0]
        ax_b.scatter(
            [xb_pos[-1]],
            [lr_20k],
            marker="P",
            s=95,
            color="#1f77b4",
            edgecolors="black",
            zorder=7,
            label=f"LogReg (20k Train @ 5k Test: {lr_20k:.3f})",
        )
        ax_b.scatter(
            [xb_pos[-1]],
            [rf_20k],
            marker="X",
            s=95,
            color="#2ca02c",
            edgecolors="black",
            zorder=7,
            label=f"RF (20k Train @ 5k Test: {rf_20k:.3f})",
        )

    ax_b.set_title(
        "Sweep B: Fixed 350 Train vs. Test Size Scaling (50 → Full 5,000)",
        fontweight="bold",
    )
    ax_b.set_xticks(xb_pos)
    ax_b.set_xticklabels(xb_labels)
    ax_b.set_xlabel("Test Samples (Effective Test Fraud Prevalence)")
    ax_b.set_ylabel("PR-AUC")
    ax_b.grid(True, linestyle=":", alpha=0.6)
    ax_b.legend(loc="best", fontsize=8.3, frameon=True)

    # Right: Sweep C (Constant 6% Prevalence on 100k Synthetic Pool)
    sub_c = df[df["Sweep"] == "SweepC_Constant6Pct_100kPool"].copy()
    splits_c = (
        sub_c[["Train_Samples", "Test_Samples", "Total_Samples"]]
        .drop_duplicates()
        .sort_values("Total_Samples")
    )
    xc_labels = [f"{r.Train_Samples}/{r.Test_Samples}" for r in splits_c.itertuples()]
    xc_pos = np.arange(len(xc_labels))

    for m_name, color, style in models_to_plot:
        m_df = sub_c[sub_c["Model"] == m_name].sort_values("Total_Samples")
        lw = 2.5 if "Cost-Tuned" in m_name else 1.8
        ax_c.plot(xc_pos, m_df["F1"], style, color=color, lw=lw, label=m_name)

    ax_c.set_title(
        "Sweep C: Constant 6.0% Fraud Prevalence F1 Curve (100k Pool)",
        fontweight="bold",
    )
    ax_c.set_xticks(xc_pos)
    ax_c.set_xticklabels(xc_labels)
    ax_c.set_xlabel("Train / Test Samples (Uncapped 6.0% Positives)")
    ax_c.set_ylabel("F1 Score")
    ax_c.set_ylim(-0.02, 1.02)
    ax_c.grid(True, linestyle=":", alpha=0.6)
    ax_c.legend(loc="best", fontsize=8.3, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_all_benchmarks() -> pd.DataFrame:
    t_total = time.perf_counter()
    backend_cfg = QuantumBackendConfig(
        backend="lightning.qubit",
        n_qubits=N_QUBITS,
        n_layers=2,
        shots=None,
        seed=RANDOM_STATE,
    )
    _, _, state_qnode, quantum_kernel = build_quantum_kernel_components(
        backend_config=backend_cfg
    )

    # Load standard 25k dataset (or creditcard.csv if present)
    X_25k, y_25k, source = load_fraud_dataset(
        data_path=DEFAULT_DATA_PATH, random_state=RANDOM_STATE
    )
    feature_names = list(X_25k.columns)
    X_tr_25k, X_te_25k, y_tr_25k, y_te_25k, _ = prepare_stratified_splits(
        X_25k, y_25k, test_size=0.2, random_state=RANDOM_STATE
    )
    print(f"Loaded primary dataset: {source} (train={len(y_tr_25k)}, test={len(y_te_25k)})")

    all_rows: list[dict[str, Any]] = []

    # Sweep A: Joint (train_samples, test_samples) scaling on 25k dataset
    sweep_a_configs = [
        (60, 30),
        (100, 50),
        (200, 100),
        (350, 150),
        (600, 250),
        (1000, 500),
        (1400, 700),
    ]
    for tr_n, te_n in sweep_a_configs:
        print(f"[Sweep A] Running train={tr_n}, test={te_n} ...")
        all_rows.extend(
            _evaluate_split_suite(
                sweep_name="SweepA_Joint_25kPool",
                X_train_full=X_tr_25k,
                y_train_full=y_tr_25k,
                X_test_full=X_te_25k,
                y_test_full=y_te_25k,
                feature_names=feature_names,
                train_samples=tr_n,
                test_samples=te_n,
                quantum_kernel=quantum_kernel,
                state_qnode=state_qnode,
                backend_cfg=backend_cfg,
            )
        )

    # Sweep B: Fixed train=350, varying test_samples up to full 5,000 test split
    sweep_b_test_sizes = [50, 150, 500, 1500, 5000]
    for te_n in sweep_b_test_sizes:
        print(f"[Sweep B] Running fixed train=350, test={te_n} ...")
        all_rows.extend(
            _evaluate_split_suite(
                sweep_name="SweepB_FixedTrain350_TestScaling",
                X_train_full=X_tr_25k,
                y_train_full=y_tr_25k,
                X_test_full=X_te_25k,
                y_test_full=y_te_25k,
                feature_names=feature_names,
                train_samples=350,
                test_samples=te_n,
                quantum_kernel=quantum_kernel,
                state_qnode=state_qnode,
                backend_cfg=backend_cfg,
            )
        )

    # Full 20,000 / 5,000 classical baseline reference
    print("[Full Reference] Running 20,000 train / 5,000 test classical baselines ...")
    all_rows.extend(_evaluate_full_classical_reference(X_tr_25k, y_tr_25k, X_te_25k, y_te_25k))

    # Sweep C: Constant 6.0% prevalence on a 100,000-row synthetic pool (160 train / 40 test positives)
    print("[Sweep C] Generating 100,000-row synthetic pool (uncapped 6.0% prevalence curve) ...")
    df_100k = generate_synthetic_fraud_dataset(
        n_samples=100_000, fraud_rate=0.002, random_state=RANDOM_STATE
    )
    X_100k = df_100k.drop(columns=["Class"])
    y_100k = df_100k["Class"].astype(int)
    X_tr_100k, X_te_100k, y_tr_100k, y_te_100k, _ = prepare_stratified_splits(
        X_100k, y_100k, test_size=0.2, random_state=RANDOM_STATE
    )
    for tr_n, te_n in [(100, 50), (350, 150), (700, 300), (1200, 500)]:
        print(f"[Sweep C] Running 100k-pool train={tr_n}, test={te_n} ...")
        all_rows.extend(
            _evaluate_split_suite(
                sweep_name="SweepC_Constant6Pct_100kPool",
                X_train_full=X_tr_100k,
                y_train_full=y_tr_100k,
                X_test_full=X_te_100k,
                y_test_full=y_te_100k,
                feature_names=feature_names,
                train_samples=tr_n,
                test_samples=te_n,
                quantum_kernel=quantum_kernel,
                state_qnode=state_qnode,
                backend_cfg=backend_cfg,
            )
        )

    df_all = pd.DataFrame(all_rows)
    csv_path = OUTPUT_DIR / "sample_size_comparison.csv"
    chart_a_path = OUTPUT_DIR / "sample_size_comparison.png"
    chart_bc_path = OUTPUT_DIR / "test_size_and_prevalence_comparison.png"

    df_all.to_csv(csv_path, index=False)
    plot_sweep_a_charts(df_all, chart_a_path)
    plot_sweep_b_and_c_charts(df_all, chart_bc_path)

    total_wall = time.perf_counter() - t_total
    print(f"\nCompleted {len(df_all)} model evaluations in {total_wall:.2f}s.")
    print(f"Saved CSV      : {csv_path}")
    print(f"Saved Chart A  : {chart_a_path}")
    print(f"Saved Chart BC : {chart_bc_path}")
    return df_all


if __name__ == "__main__":
    run_all_benchmarks()
