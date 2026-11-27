"""Benchmark comparison and deliverable generator for Unisys Challenge 07.

Reuses the shared benchmark suite in ``qsvm_fraud.py`` (and its underlying
``data_and_baselines.py`` pipeline) so Logistic Regression, Random Forest,
standalone QSVM, and Two-Stage (Pre-Filter + QSVM) are evaluated on the exact
same 500-sample stratified split (350 train / 150 test). Generates:
  - ``qsvm_circuit.png``: 4-qubit PennyLane quantum kernel circuit diagram
  - ``pr_comparison.png``: Precision-Recall curve comparison across all models
  - ``results.csv``: full confusion counts, classification metrics, and runtimes
"""

from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pennylane as qml
from sklearn.metrics import precision_recall_curve

from data_and_baselines import DEFAULT_DATA_PATH, RANDOM_STATE
from qsvm_fraud import (
    N_QUBITS,
    BenchmarkEntry,
    print_benchmark_summary,
    run_benchmark_suite,
)

OUTPUT_DIR = Path(__file__).resolve().parent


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
) -> None:
    """Plot and save Precision-Recall curves for all evaluated models."""
    fig, ax = plt.subplots(figsize=(8.8, 5.6))

    colors = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd"]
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
    ax.legend(loc="best", frameon=True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_benchmark_and_save(
    data_path: Path = DEFAULT_DATA_PATH,
    output_dir: Path = OUTPUT_DIR,
    train_samples: int = 350,
    test_samples: int = 150,
    n_layers: int = 2,
    kernel_mode: str = "auto",
    device_name: str = "lightning.qubit",
    low_thresh: float | None = None,
    high_thresh: float | None = None,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Run all models on a shared stratified split and save deliverables."""
    output_dir.mkdir(parents=True, exist_ok=True)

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
        random_state=random_state,
    )

    circuit_path = output_dir / "qsvm_circuit.png"
    pr_chart_path = output_dir / "pr_comparison.png"
    results_csv_path = output_dir / "results.csv"

    save_circuit_diagram(suite.kernel_qnode, circuit_path, n_qubits=N_QUBITS)
    save_pr_comparison_chart(suite.y_test, suite.entries, pr_chart_path)

    results_df = print_benchmark_summary(
        suite,
        header="Unisys Challenge 07 — Benchmark & Deliverables",
    )
    results_df.to_csv(results_csv_path, index=False)

    print()
    print(f"Saved circuit       : {circuit_path}")
    print(f"Saved PR chart      : {pr_chart_path}")
    print(f"Saved results CSV   : {results_csv_path}")
    return results_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run classical + QSVM + Two-Stage benchmark and generate deliverables."
    )
    parser.add_argument("--train-samples", type=int, default=350)
    parser.add_argument("--test-samples", type=int, default=150)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument(
        "--kernel-mode",
        choices=["auto", "qnode", "statevector"],
        default="auto",
    )
    parser.add_argument("--device", default="lightning.qubit")
    parser.add_argument("--low-thresh", type=float, default=None)
    parser.add_argument("--high-thresh", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_benchmark_and_save(
        train_samples=args.train_samples,
        test_samples=args.test_samples,
        n_layers=args.n_layers,
        kernel_mode=args.kernel_mode,
        device_name=args.device,
        low_thresh=args.low_thresh,
        high_thresh=args.high_thresh,
    )


if __name__ == "__main__":
    main()
