"""Data loading, leak-free preprocessing, and classical baselines for Unisys Challenge 07.

Loads ``E:\\unisys_codered\\data\\creditcard.csv`` when available, or falls back to
a deterministic synthetic imbalanced credit card transaction dataset (~0.2% fraud).
Performs a stratified train/test split before fitting ``RobustScaler`` strictly on
the training split, trains Logistic Regression and Random Forest baselines, and
prints an evaluation table with confusion counts and imbalance-aware metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

DEFAULT_DATA_PATH = Path(__file__).resolve().parent / "data" / "creditcard.csv"
RANDOM_STATE = 42


@dataclass(frozen=True)
class EvaluationResult:
    """Container for binary classification confusion counts and ranking metrics."""

    model: str
    tp: int
    tn: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    roc_auc: float
    pr_auc: float


def generate_synthetic_fraud_dataset(
    n_samples: int = 25_000,
    fraud_rate: float = 0.002,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Generate a synthetic imbalanced dataset matching creditcard.csv columns."""
    X_raw, y = make_classification(
        n_samples=n_samples,
        n_features=29,
        n_informative=12,
        n_redundant=8,
        n_repeated=0,
        n_classes=2,
        n_clusters_per_class=2,
        weights=[1.0 - fraud_rate, fraud_rate],
        flip_y=0.0,
        class_sep=1.25,
        random_state=random_state,
    )

    rng = np.random.default_rng(random_state)
    time_col = np.sort(rng.uniform(0.0, 172_800.0, size=n_samples))
    amount_col = np.round(np.exp(np.clip(X_raw[:, -1], -2.0, 6.0)) * 12.0, 2)

    columns = [f"V{i}" for i in range(1, 29)]
    df = pd.DataFrame(X_raw[:, :28], columns=columns)
    df.insert(0, "Time", time_col)
    df["Amount"] = amount_col
    df["Class"] = y.astype(int)
    return df


def load_fraud_dataset(
    data_path: Path = DEFAULT_DATA_PATH,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.Series, str]:
    """Load creditcard.csv if present, otherwise generate a synthetic dataset."""
    if data_path.is_file():
        df = pd.read_csv(data_path)
        if "Class" not in df.columns:
            raise ValueError(f"Expected target column 'Class' in {data_path}")
        source = f"CSV ({data_path})"
    else:
        df = generate_synthetic_fraud_dataset(random_state=random_state)
        source = f"Synthetic fallback ({data_path} not found)"

    X = df.drop(columns=["Class"])
    y = df["Class"].astype(int)
    return X, y, source


def prepare_stratified_splits(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, RobustScaler]:
    """Split data stratifying on Class, then fit RobustScaler on X_train only."""
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return (
        X_train_scaled,
        X_test_scaled,
        y_train.to_numpy(),
        y_test.to_numpy(),
        scaler,
    )


def evaluate_model(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> EvaluationResult:
    """Compute confusion matrix counts and classification/ranking metrics."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return EvaluationResult(
        model=name,
        tp=int(tp),
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        roc_auc=float(roc_auc_score(y_true, y_prob)),
        pr_auc=float(average_precision_score(y_true, y_prob)),
    )


def format_summary_table(results: list[EvaluationResult]) -> str:
    """Format model evaluation results into an aligned ASCII summary table."""
    headers = [
        "Model",
        "TP",
        "TN",
        "FP",
        "FN",
        "Precision",
        "Recall",
        "F1",
        "ROC-AUC",
        "PR-AUC",
    ]
    rows = [
        [
            r.model,
            f"{r.tp}",
            f"{r.tn}",
            f"{r.fp}",
            f"{r.fn}",
            f"{r.precision:.4f}",
            f"{r.recall:.4f}",
            f"{r.f1:.4f}",
            f"{r.roc_auc:.4f}",
            f"{r.pr_auc:.4f}",
        ]
        for r in results
    ]

    widths = [
        max(len(headers[col]), *(len(row[col]) for row in rows))
        for col in range(len(headers))
    ]

    def _format_row(values: list[str]) -> str:
        formatted = []
        for idx, val in enumerate(values):
            formatted.append(val.ljust(widths[idx]) if idx == 0 else val.rjust(widths[idx]))
        return " | ".join(formatted)

    separator = "-+-".join("-" * w for w in widths)
    lines = [_format_row(headers), separator, *(_format_row(row) for row in rows)]
    return "\n".join(lines)


def train_and_evaluate_baselines(
    data_path: Path = DEFAULT_DATA_PATH,
    random_state: int = RANDOM_STATE,
) -> list[EvaluationResult]:
    """Run the full data loading, scaling, training, and evaluation pipeline."""
    X, y, source = load_fraud_dataset(data_path=data_path, random_state=random_state)
    fraud_count = int(y.sum())
    fraud_pct = 100.0 * fraud_count / len(y)

    print(f"Dataset source : {source}")
    print(f"Total samples  : {len(y)} | Features: {X.shape[1]}")
    print(f"Fraud cases    : {fraud_count} ({fraud_pct:.3f}%)")

    X_train, X_test, y_train, y_test, _ = prepare_stratified_splits(
        X, y, test_size=0.2, random_state=random_state
    )
    print(
        f"Train split    : {len(y_train)} samples ({int(y_train.sum())} fraud) | "
        f"Test split: {len(y_test)} samples ({int(y_test.sum())} fraud)"
    )

    models = [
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

    results: list[EvaluationResult] = []
    for name, clf in models:
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)[:, 1]
        results.append(evaluate_model(name, y_test, y_pred, y_prob))

    print()
    print(format_summary_table(results))
    return results


def main() -> None:
    train_and_evaluate_baselines()


if __name__ == "__main__":
    main()
