"""Benchmark comparison and deliverable generator for HQNN implementation.

Reuses the shared benchmark suite in ``hqnn_fraud.py`` (and its underlying
``data_and_baselines.py`` pipeline) so Logistic Regression, Random Forest,
standalone HQNN, Two-Stage (Pre-Filter + HQNN) are evaluated on the exact same
500-sample stratified split (350 train / 150 test). Generates:
  - ``hqnn_circuit.png``: 4-qubit PennyLane HQNN circuit diagram
  - ``pr_comparison.png``: Precision-Recall curve comparison across evaluated models
  - ``results.csv``: full confusion counts, metrics, and runtimes
"""

from __future__ import annotations

import argparse
from io import BytesIO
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

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_and_baselines import (
    DEFAULT_DATA_PATH,
    RANDOM_STATE,
    evaluate_model,
    load_fraud_dataset,
    prepare_stratified_splits,
)
from hqnn_fraud import (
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


def save_circuit_diagram(quantum_qnode, output_path: Path, n_qubits: int = N_QUBITS) -> None:
    """Render and save the 4-qubit HQNN circuit diagram."""
    sample_x = np.linspace(0.2, 1.4, n_qubits)
    sample_weights = np.zeros((2, n_qubits))
    raw = qml.draw_mpl(
        quantum_qnode,
        decimals=2,
        style="pennylane",
        max_length=28,
    )(sample_x, sample_weights)

    figs = [raw[0]] if isinstance(raw[0], plt.Figure) else [item[0] for item in raw]
    title = "Unisys Challenge 07 — 4-Qubit HQNN Circuit (ZZ-Style Variational)"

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

    prevalence = float(np.mean(y_test))
    ax.axhline(
        prevalence,
        linestyle="--",
        color="#666666",
        linewidth=1.3,
        label=f"No-skill baseline (prevalence = {prevalence:.4f})",
    )

    ax.set_title("Precision-Recall Curve Comparison (Credit Card Fraud Detection - HQNN)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best", frameon=True, fontsize=8.8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_combined_deliverables_dataframe(
    base_df: pd.DataFrame,
    y_test: np.ndarray,
    entries: list[BenchmarkEntry],
    reduction_comparison: list[ReductionComparisonEntry] | None = None,
    active_reduction: str = "pca",
) -> pd.DataFrame:
    """Combine core 500-sample benchmark and alternate 4-feature reduction rows."""
    enriched_rows: list[dict[str, object]] = []
    for row_dict, entry in zip(base_df.to_dict(orient="records"), entries):
        enriched_rows.append(
            {
                **row_dict,
                "Threshold": 0.50,
                "Expected_Cost": np.nan,
                "Escalation_Rate": np.nan,
                "Fallback_Count": np.nan,
                "P95_Latency_ms": np.nan,
            }
        )

    for comp in reduction_comparison or []:
        if comp.reduction == active_reduction:
            continue
        enriched_rows.append(
            {
                "Model": comp.label,
                "TP": comp.metrics.tp,
                "TN": comp.metrics.tn,
                "FP": comp.metrics.fp,
                "FN": comp.metrics.fn,
                "Precision": round(comp.metrics.precision, 4),
                "Recall": round(comp.metrics.recall, 4),
                "F1": round(comp.metrics.f1, 4),
                "ROC-AUC": round(comp.metrics.roc_auc, 4),
                "PR-AUC": round(comp.metrics.pr_auc, 4),
                "Runtime_s": round(comp.runtime_s, 4),
                "Threshold": 0.50,
                "Expected_Cost": np.nan,
                "Escalation_Rate": np.nan,
                "Fallback_Count": np.nan,
                "P95_Latency_ms": np.nan,
            }
        )

    return pd.DataFrame(enriched_rows)


def run_deliverables(
    data_path: Path = DEFAULT_DATA_PATH,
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
) -> None:
    """Run the unified benchmark and generate all deliverables."""
    print("=== HQNN Deliverables Generation ===")
    print()

    suite = run_benchmark_suite(
        data_path=data_path,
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

    df = print_benchmark_summary(
        suite,
        header="HQNN Benchmark Results",
    )

    # Save circuit diagram
    circuit_path = OUTPUT_DIR / "hqnn_circuit.png"
    save_circuit_diagram(suite.quantum_qnode, circuit_path, n_qubits=N_QUBITS)
    print(f"\nCircuit diagram saved to: {circuit_path}")

    # Save PR comparison chart
    pr_path = OUTPUT_DIR / "pr_comparison.png"
    save_pr_comparison_chart(
        suite.y_test,
        suite.entries,
        pr_path,
        reduction_comparison=suite.reduction_comparison,
        active_reduction=suite.reduction,
    )
    print(f"PR comparison chart saved to: {pr_path}")

    # Save results CSV
    combined_df = build_combined_deliverables_dataframe(
        df,
        suite.y_test,
        suite.entries,
        reduction_comparison=suite.reduction_comparison,
        active_reduction=suite.reduction,
    )
    csv_path = OUTPUT_DIR / "results.csv"
    combined_df.to_csv(csv_path, index=False)
    print(f"Results CSV saved to: {csv_path}")

    print("\n=== Deliverables Generation Complete ===")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate HQNN deliverables (circuit diagram, PR curves, results CSV)."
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
        help="4-feature reduction strategy (default: pca).",
    )
    parser.add_argument(
        "--device",
        "--backend",
        dest="device",
        default="lightning.qubit",
        help="PennyLane backend name (default: lightning.qubit).",
    )
    parser.add_argument(
        "--shots",
        type=int,
        default=None,
        help="Optional measurement shots (default: None analytic).",
    )
    parser.add_argument(
        "--low-thresh",
        type=float,
        default=None,
        help="Optional lower pre-filter probability bound.",
    )
    parser.add_argument(
        "--high-thresh",
        type=float,
        default=None,
        help="Optional upper pre-filter probability bound.",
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
    run_deliverables(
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
