"""Benchmark comparison and deliverable generator for Unisys Challenge 07.

Reuses the shared benchmark suite in ``qsvm_fraud.py`` (and its underlying
``data_and_baselines.py`` pipeline) so Logistic Regression, Random Forest,
standalone QSVM, Two-Stage (Pre-Filter + QSVM), and the field-guardrailed
Two-Stage pipeline (``field_guardrails.py``) are evaluated on the exact same
500-sample stratified split (350 train / 150 test). Generates:
  - ``qsvm_circuit.png``: 4-qubit PennyLane quantum kernel circuit diagram
  - ``pr_comparison.png``: Precision-Recall curve comparison across evaluated models
  - ``results.csv``: full confusion counts, metrics, guardrail telemetry, and runtimes
  - ``field_guardrails.log``: structured operational log of guardrail metrics
"""

from __future__ import annotations

import argparse
from io import BytesIO
import json
import logging
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pennylane as qml
from sklearn.metrics import precision_recall_curve

from data_and_baselines import (
    DEFAULT_DATA_PATH,
    RANDOM_STATE,
    evaluate_model,
    load_fraud_dataset,
    prepare_stratified_splits,
)
from field_guardrails import (
    VALID_STAGE1_MODELS,
    GuardrailBenchmarkResult,
    compute_expected_cost,
    fit_calibrated_classical_stage1,
    run_guardrailed_two_stage,
)
from qsvm_fraud import (
    N_QUBITS,
    VALID_REDUCTION_MODES,
    BenchmarkEntry,
    ReductionComparisonEntry,
    build_results_dataframe,
    print_benchmark_summary,
    run_benchmark_suite,
    select_stratified_subset,
)

OUTPUT_DIR = Path(__file__).resolve().parent
logger = logging.getLogger("field_guardrails")


def configure_guardrail_file_logger(log_path: Path) -> None:
    """Attach a UTF-8 file handler to the field_guardrails logger without duplicating handlers."""
    logger.setLevel(logging.INFO)
    resolved = log_path.resolve()
    for handler in list(logger.handlers):
        if isinstance(handler, logging.FileHandler) and Path(handler.baseFilename).resolve() == resolved:
            return
    file_handler = logging.FileHandler(resolved, mode="a", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s | %(name)s | %(levelname)s | %(message)s")
    )
    logger.addHandler(file_handler)


def save_circuit_diagram(kernel_qnode, output_path: Path, n_qubits: int = N_QUBITS) -> None:
    """Render and save the 4-qubit compute-uncompute quantum kernel circuit."""
    sample_x1 = np.linspace(0.2, 1.4, n_qubits)
    sample_x2 = np.linspace(0.4, 1.6, n_qubits)
    raw = qml.draw_mpl(
        kernel_qnode,
        decimals=2,
        style="pennylane",
        max_length=28,
    )(sample_x1, sample_x2)

    figs = [raw[0]] if isinstance(raw[0], plt.Figure) else [item[0] for item in raw]
    title = "Unisys Challenge 07 — 4-Qubit ZZ Quantum Kernel Circuit (Compute-Uncompute)"

    if len(figs) == 1:
        fig = figs[0]
        fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return

    rendered_pages = []
    for subfig in figs:
        buf = BytesIO()
        subfig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        plt.close(subfig)
        buf.seek(0)
        rendered_pages.append(mpimg.imread(buf))

    max_w = max(page.shape[1] for page in rendered_pages)
    padded_pages = []
    for page in rendered_pages:
        if page.shape[1] < max_w:
            pad_w = max_w - page.shape[1]
            white_pad = np.ones((page.shape[0], pad_w, page.shape[2]), dtype=page.dtype)
            page = np.concatenate([page, white_pad], axis=1)
        padded_pages.append(page)

    combined = np.concatenate(padded_pages, axis=0)
    combined_fig, ax = plt.subplots(
        figsize=(max_w / 150.0, combined.shape[0] / 150.0),
        dpi=150,
    )
    ax.imshow(combined)
    ax.axis("off")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    combined_fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(combined_fig)


def save_pr_comparison_chart(
    y_test: np.ndarray,
    entries: list[BenchmarkEntry],
    output_path: Path,
    guardrail_result: GuardrailBenchmarkResult | None = None,
    reduction_comparison: list[ReductionComparisonEntry] | None = None,
    active_reduction: str = "pca",
) -> None:
    """Plot and save Precision-Recall curves for all evaluated models."""
    fig, ax = plt.subplots(figsize=(9.2, 6.0))

    colors = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#ff7f0e", "#17becf"]
    for idx, entry in enumerate(entries):
        precision, recall, _ = precision_recall_curve(y_test, entry.y_prob)
        label = f"{entry.metrics.model} (PR-AUC = {entry.metrics.pr_auc:.4f})"
        ax.plot(
            recall,
            precision,
            linewidth=2.2,
            color=colors[idx % len(colors)],
            label=label,
        )

    if reduction_comparison:
        for comp in reduction_comparison:
            if comp.reduction == active_reduction:
                continue
            precision_alt, recall_alt, _ = precision_recall_curve(y_test, comp.y_prob)
            ax.plot(
                recall_alt,
                precision_alt,
                linewidth=1.9,
                linestyle=":",
                color=colors[5],
                label=f"Two-Stage ({comp.label}) (PR-AUC = {comp.metrics.pr_auc:.4f})",
            )

    if guardrail_result is not None:
        precision_g, recall_g, _ = precision_recall_curve(
            y_test, guardrail_result.scoring.y_prob
        )
        ax.plot(
            recall_g,
            precision_g,
            linewidth=2.2,
            linestyle="-.",
            color=colors[4],
            label=(
                f"Two-Stage Guardrailed [0.20, 0.80] "
                f"(PR-AUC = {guardrail_result.tuned_metrics.pr_auc:.4f})"
            ),
        )
        ax.scatter(
            [guardrail_result.default_metrics.recall],
            [guardrail_result.default_metrics.precision],
            color="#444444",
            marker="o",
            s=55,
            zorder=5,
            label="Guardrailed @ t=0.50",
        )
        ax.scatter(
            [guardrail_result.tuned_metrics.recall],
            [guardrail_result.tuned_metrics.precision],
            color="#ff7f0e",
            marker="*",
            s=110,
            zorder=6,
            label=f"Guardrailed @ t*={guardrail_result.tuned_threshold:.4f}",
        )

    prevalence = float(np.mean(y_test))
    ax.axhline(
        prevalence,
        linestyle="--",
        color="#666666",
        linewidth=1.3,
        label=f"No-skill baseline (prevalence = {prevalence:.4f})",
    )

    ax.set_title("Precision-Recall Curve Comparison (Credit Card Fraud Detection)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best", frameon=True, fontsize=8.8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def format_guardrail_comparison_table(guardrail: GuardrailBenchmarkResult) -> str:
    """Format side-by-side default (0.50) vs. cost-tuned Two-Stage metrics."""
    headers = [
        "Model",
        "Threshold",
        "TP",
        "TN",
        "FP",
        "FN",
        "Precision",
        "Recall",
        "F1",
        "ROC-AUC",
        "PR-AUC",
        "Expected_Cost",
        "Runtime_s",
    ]
    rows_data = [
        (
            "Two-Stage Guardrailed (Default 0.50)",
            0.50,
            guardrail.default_metrics,
            guardrail.default_cost,
            guardrail.runtime_s,
        ),
        (
            "Two-Stage Guardrailed (Cost-Tuned)",
            guardrail.tuned_threshold,
            guardrail.tuned_metrics,
            guardrail.tuned_cost,
            guardrail.runtime_s,
        ),
    ]

    str_rows = [
        [
            label,
            f"{thresh:.4f}",
            f"{m.tp}",
            f"{m.tn}",
            f"{m.fp}",
            f"{m.fn}",
            f"{m.precision:.4f}",
            f"{m.recall:.4f}",
            f"{m.f1:.4f}",
            f"{m.roc_auc:.4f}",
            f"{m.pr_auc:.4f}",
            f"{cost:.1f}",
            f"{rt:.4f}",
        ]
        for label, thresh, m, cost, rt in rows_data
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


def print_and_log_guardrails(
    guardrail: GuardrailBenchmarkResult,
    log_path: Path,
    reduction_comparison: list[ReductionComparisonEntry] | None = None,
) -> None:
    """Print guardrail telemetry + default vs. cost-tuned Two-Stage table and persist log."""
    print()
    print("=== Field Guardrails — Stage-2 QSVM Fallback & Cost-Tuned Threshold ===")
    print(
        f"Cost model          : fn_cost={guardrail.fn_cost:.1f}, fp_cost={guardrail.fp_cost:.1f} "
        f"(train OOF cost: default 0.50={guardrail.oof_default_cost:.1f} -> "
        f"tuned={guardrail.oof_tuned_cost:.1f})"
    )
    print(
        f"Gray-zone routing   : band=[{guardrail.low_band:.2f}, {guardrail.high_band:.2f}] | "
        f"timeout_s={guardrail.timeout_s:.2f}s"
    )
    print(f"tuned_threshold     : {guardrail.tuned_threshold:.4f}")
    print(
        f"escalation_rate     : {guardrail.escalation_rate:.4f} "
        f"({guardrail.escalated_count}/{guardrail.test_count}, "
        f"{100.0 * guardrail.escalation_rate:.2f}%)"
    )
    print(f"fallback_count      : {guardrail.fallback_count}")
    print(f"p95_latency_ms      : {guardrail.p95_latency_ms:.3f}")
    print()
    print(format_guardrail_comparison_table(guardrail))

    payload = {
        "tuned_threshold": round(guardrail.tuned_threshold, 6),
        "escalation_rate": round(guardrail.escalation_rate, 6),
        "escalated_count": guardrail.escalated_count,
        "test_count": guardrail.test_count,
        "fallback_count": guardrail.fallback_count,
        "p95_latency_ms": round(guardrail.p95_latency_ms, 4),
        "low_band": guardrail.low_band,
        "high_band": guardrail.high_band,
        "timeout_s": guardrail.timeout_s,
        "fn_cost": guardrail.fn_cost,
        "fp_cost": guardrail.fp_cost,
        "oof_default_cost": round(guardrail.oof_default_cost, 4),
        "oof_tuned_cost": round(guardrail.oof_tuned_cost, 4),
        "two_stage_default_0_50": {
            "threshold": 0.50,
            "tp": guardrail.default_metrics.tp,
            "tn": guardrail.default_metrics.tn,
            "fp": guardrail.default_metrics.fp,
            "fn": guardrail.default_metrics.fn,
            "precision": round(guardrail.default_metrics.precision, 4),
            "recall": round(guardrail.default_metrics.recall, 4),
            "f1": round(guardrail.default_metrics.f1, 4),
            "roc_auc": round(guardrail.default_metrics.roc_auc, 4),
            "pr_auc": round(guardrail.default_metrics.pr_auc, 4),
            "expected_cost": round(guardrail.default_cost, 4),
        },
        "two_stage_cost_tuned": {
            "threshold": round(guardrail.tuned_threshold, 6),
            "tp": guardrail.tuned_metrics.tp,
            "tn": guardrail.tuned_metrics.tn,
            "fp": guardrail.tuned_metrics.fp,
            "fn": guardrail.tuned_metrics.fn,
            "precision": round(guardrail.tuned_metrics.precision, 4),
            "recall": round(guardrail.tuned_metrics.recall, 4),
            "f1": round(guardrail.tuned_metrics.f1, 4),
            "roc_auc": round(guardrail.tuned_metrics.roc_auc, 4),
            "pr_auc": round(guardrail.tuned_metrics.pr_auc, 4),
            "expected_cost": round(guardrail.tuned_cost, 4),
        },
        "two_stage_reduction_comparison": [
            {
                "reduction": comp.reduction,
                "label": comp.label,
                "detail": comp.detail,
                "pr_auc": round(comp.metrics.pr_auc, 4),
                "recall": round(comp.metrics.recall, 4),
                "f1": round(comp.metrics.f1, 4),
                "precision": round(comp.metrics.precision, 4),
                "roc_auc": round(comp.metrics.roc_auc, 4),
                "runtime_s": round(comp.runtime_s, 4),
            }
            for comp in (reduction_comparison or [])
        ],
    }
    logger.info("Guardrail benchmark report: %s", json.dumps(payload, sort_keys=True))


def run_stage1_ensemble_comparison(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    fn_cost: float = 10.0,
    fp_cost: float = 1.0,
    low_band: float = 0.20,
    high_band: float = 0.80,
    timeout_s: float = 2.0,
    w_lr: float = 0.5,
    w_xgb: float = 0.5,
    n_layers: int = 2,
    kernel_mode: str = "auto",
    reduction: str = "pca",
    device_name: str = "lightning.qubit",
    random_state: int = RANDOM_STATE,
) -> list[dict[str, object]]:
    """Compare calibrated LR, XGBoost, Soft Voting, and their Two-Stage QSVM hybrids."""
    model_specs = [
        ("logreg", "Logistic Regression (Calibrated)", "Two-Stage (LR + QSVM)"),
        ("xgboost", "XGBoost (Calibrated)", "Two-Stage (XGBoost + QSVM)"),
        (
            "soft_voting",
            f"Soft Voting (LR {w_lr:.2f} + XGB {w_xgb:.2f})",
            "Two-Stage (Soft Voting + QSVM)",
        ),
    ]
    rows: list[dict[str, object]] = []

    for mode_key, standalone_label, two_stage_label in model_specs:
        # 1. Standalone calibrated classical model
        t0 = time.perf_counter()
        clf = fit_calibrated_classical_stage1(
            X_train,
            y_train,
            random_state=random_state,
            stage1_model=mode_key,
            w_lr=w_lr,
            w_xgb=w_xgb,
        )
        per_sample_ms: list[float] = []
        p_test_list: list[float] = []
        for idx in range(len(X_test)):
            ts = time.perf_counter()
            p_val = float(clf.predict_proba(X_test[idx : idx + 1])[0, 1])
            per_sample_ms.append((time.perf_counter() - ts) * 1000.0)
            p_test_list.append(p_val)
        standalone_runtime_s = time.perf_counter() - t0
        p_test = np.asarray(p_test_list, dtype=float)
        y_pred = (p_test >= 0.50).astype(int)
        m_std = evaluate_model(standalone_label, y_test, y_pred, p_test)
        cost_std = compute_expected_cost(y_test, y_pred, fn_cost=fn_cost, fp_cost=fp_cost)
        rows.append(
            {
                "Model": standalone_label,
                "TP": m_std.tp,
                "TN": m_std.tn,
                "FP": m_std.fp,
                "FN": m_std.fn,
                "Precision": round(m_std.precision, 4),
                "Recall": round(m_std.recall, 4),
                "F1": round(m_std.f1, 4),
                "ROC-AUC": round(m_std.roc_auc, 4),
                "PR-AUC": round(m_std.pr_auc, 4),
                "Runtime_s": round(standalone_runtime_s, 4),
                "Threshold": 0.50,
                "Expected_Cost": round(cost_std, 4),
                "Escalation_Rate": 0.0,
                "Fallback_Count": 0,
                "P95_Latency_ms": round(float(np.percentile(per_sample_ms, 95)), 4),
            }
        )

        # 2. Corresponding Two-Stage guardrailed hybrid (cost-tuned via OOF CV)
        gr = run_guardrailed_two_stage(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            fn_cost=fn_cost,
            fp_cost=fp_cost,
            low_band=low_band,
            high_band=high_band,
            timeout_s=timeout_s,
            n_layers=n_layers,
            kernel_mode=kernel_mode,
            reduction=reduction,
            stage1_model=mode_key,
            w_lr=w_lr,
            w_xgb=w_xgb,
            device_name=device_name,
            random_state=random_state,
        )
        m_ts = gr.tuned_metrics
        rows.append(
            {
                "Model": two_stage_label,
                "TP": m_ts.tp,
                "TN": m_ts.tn,
                "FP": m_ts.fp,
                "FN": m_ts.fn,
                "Precision": round(m_ts.precision, 4),
                "Recall": round(m_ts.recall, 4),
                "F1": round(m_ts.f1, 4),
                "ROC-AUC": round(m_ts.roc_auc, 4),
                "PR-AUC": round(m_ts.pr_auc, 4),
                "Runtime_s": round(gr.runtime_s, 4),
                "Threshold": round(gr.tuned_threshold, 4),
                "Expected_Cost": round(gr.tuned_cost, 4),
                "Escalation_Rate": round(gr.escalation_rate, 4),
                "Fallback_Count": gr.fallback_count,
                "P95_Latency_ms": round(gr.p95_latency_ms, 4),
            }
        )

    return rows


def format_stage1_ensemble_comparison_table(rows: list[dict[str, object]]) -> str:
    """Format side-by-side comparison of LR, XGBoost, Soft Voting, and Two-Stage hybrids."""
    headers = [
        "Model",
        "PR-AUC",
        "ROC-AUC",
        "Precision",
        "Recall",
        "F1",
        "FP",
        "FN",
        "Expected_Cost",
        "Runtime_s",
        "P95_Latency_ms",
        "Escalation_Rate",
    ]
    str_rows = [
        [
            str(r["Model"]),
            f"{float(r['PR-AUC']):.4f}",
            f"{float(r['ROC-AUC']):.4f}",
            f"{float(r['Precision']):.4f}",
            f"{float(r['Recall']):.4f}",
            f"{float(r['F1']):.4f}",
            f"{int(r['FP'])}",
            f"{int(r['FN'])}",
            f"{float(r['Expected_Cost']):.1f}",
            f"{float(r['Runtime_s']):.4f}",
            f"{float(r['P95_Latency_ms']):.3f}",
            f"{float(r['Escalation_Rate']):.4f}",
        ]
        for r in rows
    ]
    widths = [
        max(len(headers[col]), *(len(row[col]) for row in str_rows))
        for col in range(len(headers))
    ]

    def _fmt(values: list[str]) -> str:
        return " | ".join(
            val.ljust(widths[i]) if i == 0 else val.rjust(widths[i])
            for i, val in enumerate(values)
        )

    sep = "-+-".join("-" * w for w in widths)
    return "\n".join([_fmt(headers), sep, *(_fmt(r) for r in str_rows)])


def build_combined_deliverables_dataframe(
    base_df: pd.DataFrame,
    y_test: np.ndarray,
    entries: list[BenchmarkEntry],
    guardrail: GuardrailBenchmarkResult,
    reduction_comparison: list[ReductionComparisonEntry] | None = None,
    active_reduction: str = "pca",
    ensemble_rows: list[dict[str, object]] | None = None,
) -> pd.DataFrame:
    """Combine core 500-sample benchmark, alternate 4-feature reduction, and Guardrailed rows."""
    enriched_rows: list[dict[str, object]] = []
    for row_dict, entry in zip(base_df.to_dict(orient="records"), entries):
        y_pred_050 = (entry.y_prob >= 0.50).astype(int)
        cost_050 = compute_expected_cost(
            y_test,
            y_pred_050,
            fn_cost=guardrail.fn_cost,
            fp_cost=guardrail.fp_cost,
        )
        enriched_rows.append(
            {
                **row_dict,
                "Threshold": 0.50,
                "Expected_Cost": round(cost_050, 4),
                "Escalation_Rate": np.nan,
                "Fallback_Count": np.nan,
                "P95_Latency_ms": np.nan,
            }
        )

    for comp in reduction_comparison or []:
        if comp.reduction == active_reduction:
            continue
        m = comp.metrics
        cost_alt = compute_expected_cost(
            y_test,
            (comp.y_prob >= 0.50).astype(int),
            fn_cost=guardrail.fn_cost,
            fp_cost=guardrail.fp_cost,
        )
        enriched_rows.append(
            {
                "Model": f"Two-Stage (Pre-Filter + QSVM, {comp.label})",
                "TP": m.tp,
                "TN": m.tn,
                "FP": m.fp,
                "FN": m.fn,
                "Precision": round(m.precision, 4),
                "Recall": round(m.recall, 4),
                "F1": round(m.f1, 4),
                "ROC-AUC": round(m.roc_auc, 4),
                "PR-AUC": round(m.pr_auc, 4),
                "Runtime_s": round(comp.runtime_s, 4),
                "Threshold": 0.50,
                "Expected_Cost": round(cost_alt, 4),
                "Escalation_Rate": np.nan,
                "Fallback_Count": np.nan,
                "P95_Latency_ms": np.nan,
            }
        )

    for label, thresh, metrics, cost in [
        (
            "Two-Stage Guardrailed (Default 0.50)",
            0.50,
            guardrail.default_metrics,
            guardrail.default_cost,
        ),
        (
            "Two-Stage Guardrailed (Cost-Tuned)",
            round(guardrail.tuned_threshold, 4),
            guardrail.tuned_metrics,
            guardrail.tuned_cost,
        ),
    ]:
        enriched_rows.append(
            {
                "Model": label,
                "TP": metrics.tp,
                "TN": metrics.tn,
                "FP": metrics.fp,
                "FN": metrics.fn,
                "Precision": round(metrics.precision, 4),
                "Recall": round(metrics.recall, 4),
                "F1": round(metrics.f1, 4),
                "ROC-AUC": round(metrics.roc_auc, 4),
                "PR-AUC": round(metrics.pr_auc, 4),
                "Runtime_s": round(guardrail.runtime_s, 4),
                "Threshold": thresh,
                "Expected_Cost": round(cost, 4),
                "Escalation_Rate": round(guardrail.escalation_rate, 4),
                "Fallback_Count": guardrail.fallback_count,
                "P95_Latency_ms": round(guardrail.p95_latency_ms, 4),
            }
        )

    if ensemble_rows:
        for extra_row in ensemble_rows:
            enriched_rows.append(dict(extra_row))

    return pd.DataFrame(enriched_rows)


def run_benchmark_and_save(
    data_path: Path = DEFAULT_DATA_PATH,
    output_dir: Path = OUTPUT_DIR,
    train_samples: int = 350,
    test_samples: int = 150,
    n_layers: int = 2,
    kernel_mode: str = "auto",
    reduction: str = "pca",
    stage1_model: str = "logreg",
    w_lr: float = 0.5,
    w_xgb: float = 0.5,
    device_name: str = "lightning.qubit",
    low_thresh: float | None = None,
    high_thresh: float | None = None,
    fn_cost: float = 10.0,
    fp_cost: float = 1.0,
    low_band: float = 0.20,
    high_band: float = 0.80,
    timeout_s: float = 2.0,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Run all models + field guardrails on a shared 500-sample split and save deliverables."""
    output_dir.mkdir(parents=True, exist_ok=True)
    guardrail_log_path = output_dir / "field_guardrails.log"
    configure_guardrail_file_logger(guardrail_log_path)

    suite = run_benchmark_suite(
        data_path=data_path,
        smoke_test=False,
        train_samples=train_samples,
        test_samples=test_samples,
        n_layers=n_layers,
        kernel_mode=kernel_mode,
        device_name=device_name,
        low_thresh=low_thresh,
        high_thresh=high_thresh,
        reduction=reduction,
        random_state=random_state,
    )

    if suite.X_train is not None and suite.y_train is not None and suite.X_test is not None:
        X_train_sub = suite.X_train
        y_train_sub = suite.y_train
        X_test_sub = suite.X_test
        y_test_sub = suite.y_test
    else:
        min_train_pos = max(4, int(round(0.06 * train_samples)))
        min_test_pos = max(2, int(round(0.06 * test_samples)))
        X, y, _ = load_fraud_dataset(data_path=data_path, random_state=random_state)
        X_tr_scaled, X_te_scaled, y_tr_full, y_te_full, _ = prepare_stratified_splits(
            X, y, test_size=0.2, random_state=random_state
        )
        X_train_sub, y_train_sub = select_stratified_subset(
            X_tr_scaled,
            y_tr_full,
            n_samples=train_samples,
            min_positives=min_train_pos,
            random_state=random_state,
        )
        X_test_sub, y_test_sub = select_stratified_subset(
            X_te_scaled,
            y_te_full,
            n_samples=test_samples,
            min_positives=min_test_pos,
            random_state=random_state + 1,
        )

    guardrail = run_guardrailed_two_stage(
        X_train=X_train_sub,
        y_train=y_train_sub,
        X_test=X_test_sub,
        y_test=y_test_sub,
        fn_cost=fn_cost,
        fp_cost=fp_cost,
        low_band=low_band,
        high_band=high_band,
        timeout_s=timeout_s,
        n_layers=n_layers,
        kernel_mode=kernel_mode,
        reduction=reduction,
        stage1_model=stage1_model,
        w_lr=w_lr,
        w_xgb=w_xgb,
        device_name=device_name,
        random_state=random_state,
    )

    ensemble_rows = run_stage1_ensemble_comparison(
        X_train=X_train_sub,
        y_train=y_train_sub,
        X_test=X_test_sub,
        y_test=y_test_sub,
        fn_cost=fn_cost,
        fp_cost=fp_cost,
        low_band=low_band,
        high_band=high_band,
        timeout_s=timeout_s,
        w_lr=w_lr,
        w_xgb=w_xgb,
        n_layers=n_layers,
        kernel_mode=kernel_mode,
        reduction=reduction,
        device_name=device_name,
        random_state=random_state,
    )

    circuit_path = output_dir / "qsvm_circuit.png"
    pr_chart_path = output_dir / "pr_comparison.png"
    results_csv_path = output_dir / "results.csv"

    save_circuit_diagram(suite.kernel_qnode, circuit_path, n_qubits=N_QUBITS)
    save_pr_comparison_chart(
        suite.y_test,
        suite.entries,
        pr_chart_path,
        guardrail_result=guardrail,
        reduction_comparison=suite.reduction_comparison,
        active_reduction=suite.reduction,
    )

    base_df = print_benchmark_summary(
        suite,
        header="Unisys Challenge 07 — Benchmark & Deliverables",
    )
    print_and_log_guardrails(
        guardrail,
        log_path=guardrail_log_path,
        reduction_comparison=suite.reduction_comparison,
    )
    print()
    print("=== Stage-1 Classical & Soft-Voting Ensemble vs. Two-Stage QSVM Hybrids ===")
    print(format_stage1_ensemble_comparison_table(ensemble_rows))
    logger.info("Stage-1 ensemble comparison: %s", json.dumps(ensemble_rows, sort_keys=True))

    combined_df = build_combined_deliverables_dataframe(
        base_df=base_df,
        y_test=suite.y_test,
        entries=suite.entries,
        guardrail=guardrail,
        reduction_comparison=suite.reduction_comparison,
        active_reduction=suite.reduction,
        ensemble_rows=ensemble_rows,
    )
    combined_df.to_csv(results_csv_path, index=False)

    print()
    print(f"Saved circuit       : {circuit_path}")
    print(f"Saved PR chart      : {pr_chart_path}")
    print(f"Saved results CSV   : {results_csv_path}")
    print(f"Saved guardrail log : {guardrail_log_path}")
    return combined_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run classical + QSVM + Two-Stage benchmark with field guardrails and generate deliverables."
    )
    parser.add_argument("--train-samples", type=int, default=350)
    parser.add_argument("--test-samples", type=int, default=150)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument(
        "--kernel-mode",
        choices=["auto", "qnode", "statevector"],
        default="auto",
    )
    parser.add_argument(
        "--reduction",
        choices=list(VALID_REDUCTION_MODES),
        default="pca",
    )
    parser.add_argument(
        "--stage1-model",
        choices=list(VALID_STAGE1_MODELS),
        default="logreg",
    )
    parser.add_argument("--w-lr", type=float, default=0.5)
    parser.add_argument("--w-xgb", type=float, default=0.5)
    parser.add_argument("--device", default="lightning.qubit")
    parser.add_argument("--low-thresh", type=float, default=None)
    parser.add_argument("--high-thresh", type=float, default=None)
    parser.add_argument("--fn-cost", type=float, default=10.0)
    parser.add_argument("--fp-cost", type=float, default=1.0)
    parser.add_argument("--low-band", type=float, default=0.20)
    parser.add_argument("--high-band", type=float, default=0.80)
    parser.add_argument("--timeout-s", type=float, default=2.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_benchmark_and_save(
        train_samples=args.train_samples,
        test_samples=args.test_samples,
        n_layers=args.n_layers,
        kernel_mode=args.kernel_mode,
        reduction=args.reduction,
        stage1_model=args.stage1_model,
        w_lr=args.w_lr,
        w_xgb=args.w_xgb,
        device_name=args.device,
        low_thresh=args.low_thresh,
        high_thresh=args.high_thresh,
        fn_cost=args.fn_cost,
        fp_cost=args.fp_cost,
        low_band=args.low_band,
        high_band=args.high_band,
        timeout_s=args.timeout_s,
    )


if __name__ == "__main__":
    main()
