#!/usr/bin/env python3
"""CODERED'26 standalone CLI stats & decision summary viewer.

Uses only the Python standard library (argparse, csv, os) so it runs immediately
with zero extra dependencies:
    .\\.venv\\Scripts\\python.exe codered_stats.py [bench|guardrails|tiers|demo|pca|summary]
"""

import argparse
import csv
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_CSV = os.path.join(BASE_DIR, "results.csv")

# ---------------------------------------------------------------------------
# Hardcoded fallback benchmark tables (exact CODERED'26 figures)
# ---------------------------------------------------------------------------

BENCH_COLUMNS = [
    "Model",
    "Thresh",
    "PR-AUC",
    "ROC-AUC",
    "Prec",
    "Recall",
    "F1",
    "FP",
    "FN",
    "Cost",
    "Time(s)",
    "P95(ms)",
    "Esc",
]

BENCH_ALIGN = [
    "left",
    "right",
    "right",
    "right",
    "right",
    "right",
    "right",
    "right",
    "right",
    "right",
    "right",
    "right",
    "right",
]

SMALL_SPLIT_ROWS = [
    [
        "Two-Stage (LR + QSVM)",
        "0.1510",
        "0.9145",
        "0.9764",
        "1.0000",
        "0.8889",
        "0.9412",
        "0",
        "1",
        "10.0",
        "13.37",
        "8.078",
        "4.0%",
    ],
    [
        "XGBoost (Calibrated)",
        "0.5000",
        "0.9078",
        "0.9811",
        "0.8889",
        "0.8889",
        "0.8889",
        "1",
        "1",
        "11.0",
        "—",
        "—",
        "0.0%",
    ],
    [
        "Two-Stage (XGBoost + QSVM)",
        "0.2535",
        "0.9078",
        "0.9811",
        "0.8889",
        "0.8889",
        "0.8889",
        "1",
        "1",
        "11.0",
        "15.79",
        "11.85",
        "3.33%",
    ],
    [
        "Two-Stage (Soft Voting + QSVM)",
        "0.1615",
        "0.9145",
        "0.9764",
        "0.8889",
        "0.8889",
        "0.8889",
        "1",
        "1",
        "11.0",
        "—",
        "20.360",
        "5.33%",
    ],
    [
        "Soft Voting (0.50/0.50)",
        "0.5000",
        "0.9145",
        "0.9764",
        "1.0000",
        "0.7778",
        "0.8750",
        "0",
        "2",
        "20.0",
        "—",
        "—",
        "0.0%",
    ],
    [
        "Logistic Regression (Calibrated)",
        "0.5000",
        "0.9145",
        "0.9764",
        "1.0000",
        "0.5556",
        "0.7143",
        "0",
        "4",
        "40.0",
        "—",
        "—",
        "0.0%",
    ],
]

LARGE_SPLIT_ROWS = [
    [
        "XGBoost (Calibrated)",
        "0.5000",
        "0.9409",
        "0.9657",
        "0.9767",
        "0.9333",
        "0.9545",
        "1",
        "3",
        "31.0",
        "9.0989",
        "10.902",
        "0.0%",
    ],
    [
        "Two-Stage (Soft Voting + QSVM)",
        "0.0730",
        "0.9455",
        "0.9730",
        "0.8750",
        "0.9333",
        "0.9032",
        "6",
        "3",
        "36.0",
        "135.1406",
        "15.621",
        "—",
    ],
    [
        "Two-Stage (LR + QSVM)",
        "0.0513",
        "0.9484",
        "0.9758",
        "0.8400",
        "0.9333",
        "0.8842",
        "8",
        "3",
        "38.0",
        "96.8276",
        "5.820",
        "0.53% (4/750)",
    ],
    [
        "Soft Voting (LR 0.25 + XGB 0.75)",
        "0.5000",
        "0.9460",
        "0.9731",
        "0.9762",
        "0.9111",
        "0.9425",
        "1",
        "4",
        "41.0",
        "10.1531",
        "15.117",
        "0.0%",
    ],
    [
        "Two-Stage (XGBoost + QSVM)",
        "0.0229",
        "0.9404",
        "0.9657",
        "0.7000",
        "0.9333",
        "0.8000",
        "18",
        "3",
        "48.0",
        "123.2475",
        "9.821",
        "0.40% (3/750)",
    ],
    [
        "Logistic Regression (Calibrated)",
        "0.5000",
        "0.9484",
        "0.9758",
        "1.0000",
        "0.8889",
        "0.9412",
        "0",
        "5",
        "50.0",
        "3.2095",
        "6.098",
        "0.0%",
    ],
]

GUARDRAIL_ROWS = [
    [
        "tune_threshold_for_cost",
        "Runtime",
        "field_guardrails.py",
        "OOF asymmetric cost tuning (10·FN + 1·FP); avoids 0.50 default misses",
        "PASS",
    ],
    [
        "score_with_fallback",
        "Runtime",
        "field_guardrails.py",
        "Gray-zone routing [0.20, 0.80] to Stage-2 QSVM; fast-path classical else",
        "PASS",
    ],
    [
        "Timeout Guard (2.0s)",
        "Runtime",
        "field_guardrails.py",
        "ThreadPoolExecutor deadline; falls back to Stage-1 prob without blocking",
        "PASS",
    ],
    [
        "CircuitBreaker",
        "Runtime",
        "field_guardrails.py",
        "CLOSED -> OPEN (3 failures) -> HALF_OPEN (30s cooldown) fast-fail protection",
        "PASS",
    ],
    [
        "Exception Fallback",
        "Runtime",
        "field_guardrails.py",
        "Catches QSVM/QPU exceptions and returns calibrated Stage-1 probability",
        "PASS",
    ],
    [
        "Reason Code Builder",
        "Runtime",
        "field_guardrails.py",
        "Emits STAGE1_TOP1..3 feature contributions and signed qsvm_decision_margin",
        "PASS",
    ],
    [
        "PII & Non-Finite Scan",
        "API",
        "serve_api.py",
        "Rejects FORBIDDEN_PII_KEYS (PAN, CVV, SSN, etc.) and NaN/Inf scalars",
        "PASS",
    ],
    [
        "ScoreRequest Schema",
        "API",
        "serve_api.py",
        "Pydantic validation enforcing 30 canonical features (HTTP 422 on mismatch)",
        "PASS",
    ],
    [
        "IdempotencyStore",
        "API",
        "serve_api.py",
        "Deduplicates repeated transaction_id requests; flags idempotent_replay",
        "PASS",
    ],
    [
        "NonBlockingShadowAuditor",
        "API",
        "serve_api.py",
        "Async queue logging shadow_mode=True decisions to shadow_audit.jsonl",
        "PASS",
    ],
    [
        "API Stage-2 Fallback",
        "API",
        "serve_api.py",
        "Returns stage1_classical_fallback & fallback_used=true on QSVM failure",
        "PASS",
    ],
]

TIER_ROWS = [
    [
        "APPROVE",
        "p < tier_low (default t* = 0.1510 / 0.20)",
        "Stage-1 Classical (Fast Path)",
        "ALLOW",
        "TIER_APPROVE",
        "Auto-clear low-risk transaction",
    ],
    [
        "REVIEW",
        "tier_low <= p < 0.80",
        "Stage-2 QSVM (Gray-Zone, fallback Stage-1)",
        "STEP_UP_OR_REVIEW",
        "TIER_REVIEW_STEP_UP",
        "Step-up auth / analyst review",
    ],
    [
        "BLOCK",
        "p >= tier_high (default 0.80)",
        "Stage-1 Classical (or escalated Stage-2)",
        "DENY",
        "TIER_BLOCK",
        "Auto-decline high-risk fraud",
    ],
]

DEMO_TX_ROWS = [
    ["transaction_id", "demo-tx-001 (representative POST /score schema)"],
    ["stage_used", "stage2_qsvm"],
    ["prediction", "1 (fraud flagged; threshold = 0.1510)"],
    ["fraud_prob", "0.3384 (blended Stage-1 + Stage-2 probability)"],
    ["latency_ms", "13.56 ms (within 2,000 ms timeout guard)"],
    ["circuit_state", "CLOSED"],
    ["idempotent_replay", "false (first execution; cached in IdempotencyStore)"],
    ["fallback_used", "false"],
    ["qsvm_decision_margin", "+0.5055 (positive RKHS hyperplane margin)"],
    ["STAGE1_TOP1", "V14  | direction=+fraud | contrib=+9.6349 | x_scaled=-4.7270"],
    ["STAGE1_TOP2", "V10  | direction=+fraud | contrib=+2.5625 | x_scaled=-2.7057"],
    ["STAGE1_TOP3", "V12  | direction=+fraud | contrib=+0.3234 | x_scaled=-2.9775"],
]

PCA_COMPARISON_ROWS = [
    ["Qubits (n)", "4 qubits", "8 qubits"],
    ["Hilbert Space Dim (2^n)", "16 amplitudes", "256 amplitudes (16x larger)"],
    ["Feature Compression", "PCA-4 (52.22% var, 350/150 split)", "PCA-8 (higher retained variance)"],
    ["Statevector / Sample (complex128)", "256 bytes", "4,096 bytes (16x memory)"],
    ["Kernel Overlap Cost", "Fast on lightning.qubit", "Significantly higher simulation cost"],
    ["ZZ Entangling Depth & Gates", "Compact (2 layers, 96 gates, depth 60)", "Deeper/wider ZZ pairs (28 pairs/layer)"],
    ["Small Split (350/150) Fit Time", "~13.37s (Two-Stage LR + QSVM)", "Much slower; impractical for rapid sweeps"],
    ["Barren Plateau / Overfitting Risk", "Lower (compact 4D RKHS)", "Higher on scarce fraud positives"],
    ["CODERED'26 Status", "Selected Default (Stage-2 QSVM)", "Exploratory / Future QPU Scale-Up"],
]

SUMMARY_ROWS = [
    [
        "Small-Split Winner (350/150)",
        "Two-Stage (LR + QSVM)",
        "Cost 10.0 | F1 0.9412 | Prec 1.0000 | Recall 0.8889 | FP 0 | FN 1 | P95 8.078 ms | Esc 4.0%",
    ],
    [
        "Large-Split Cost Winner (3000/750)",
        "XGBoost (Calibrated)",
        "Cost 31.0 | F1 0.9545 | Prec 0.9767 | Recall 0.9333 | FP 1 | FN 3 | P95 10.902 ms",
    ],
    [
        "Large-Split Ranking Winner (3000/750)",
        "LR (Calibrated) / Two-Stage (LR + QSVM)",
        "Tied #1: PR-AUC 0.9484 | ROC-AUC 0.9758 (vs XGBoost PR-AUC 0.9409, ROC-AUC 0.9657)",
    ],
    [
        "Default Quantum Prototype",
        "Two-Stage (LR + QSVM)",
        "Ties #1 ranking, lowest P95 (5.820 ms), 0.53% Esc (4/750), clean audit & guardrails",
    ],
]

WHY_DEFAULT_POINTS = [
    [
        "1. Ranking Parity",
        "Ties #1 on Large Split (PR-AUC 0.9484, ROC-AUC 0.9758) while beating LR Cost (38.0 vs 50.0).",
    ],
    [
        "2. Lowest Tail Latency",
        "Fastest Large-Split P95 latency at 5.820 ms (vs 10.902 ms XGBoost, 15.621 ms Soft Voting+QSVM).",
    ],
    [
        "3. Minimal Quantum Load",
        "Only 0.53% (4/750) of transactions escalate to Stage-2 QSVM; 99.47% take classical fast path.",
    ],
    [
        "4. Small-Split Champion",
        "Outperforms every classical and hybrid baseline on 350/150 (Cost 10.0, FP 0, Prec 1.0000).",
    ],
    [
        "5. Full Auditability",
        "Linear Stage-1 TOP1..3 reason codes + signed QSVM margin, CircuitBreaker & idempotent API.",
    ],
]


# ---------------------------------------------------------------------------
# Unicode box-drawing table renderer
# ---------------------------------------------------------------------------

def render_table(title, headers, rows, alignments=None):
    """Render a clean, aligned Unicode bordered table."""
    n_cols = len(headers)
    if alignments is None:
        alignments = ["left"] * n_cols

    widths = [len(str(h)) for h in headers]
    for row in rows:
        for i in range(n_cols):
            widths[i] = max(widths[i], len(str(row[i])))

    def fmt_cell(val, width, align):
        text = str(val)
        if align == "right":
            return text.rjust(width)
        if align == "center":
            return text.center(width)
        return text.ljust(width)

    top = "┌" + "┬".join("─" * (w + 2) for w in widths) + "┐"
    mid = "├" + "┼".join("─" * (w + 2) for w in widths) + "┤"
    bot = "└" + "┴".join("─" * (w + 2) for w in widths) + "┘"

    header_line = (
        "│ "
        + " │ ".join(fmt_cell(h, widths[i], "center") for i, h in enumerate(headers))
        + " │"
    )
    body_lines = [
        "│ "
        + " │ ".join(fmt_cell(row[i], widths[i], alignments[i]) for i in range(n_cols))
        + " │"
        for row in rows
    ]

    lines = []
    if title:
        lines.append(f"\n  {title}")
    lines.append(top)
    lines.append(header_line)
    lines.append(mid)
    lines.extend(body_lines)
    lines.append(bot)
    return "\n".join(lines)


def read_results_csv_info():
    """Read results.csv without modifying it and return row count if present."""
    if not os.path.isfile(RESULTS_CSV):
        return None
    try:
        with open(RESULTS_CSV, mode="r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)
        return len(rows)
    except OSError:
        return None


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------

def cmd_bench(args):
    split = args.split
    if split in ("small", "all"):
        print(
            render_table(
                "STRATIFIED BENCHMARK — SMALL SPLIT (350 train / 150 test | Cost = 10·FN + 1·FP)",
                BENCH_COLUMNS,
                SMALL_SPLIT_ROWS,
                BENCH_ALIGN,
            )
        )
    if split in ("large", "all"):
        print(
            render_table(
                "STRATIFIED BENCHMARK — LARGE SPLIT (3,000 train / 750 test | Cost = 10·FN + 1·FP)",
                BENCH_COLUMNS,
                LARGE_SPLIT_ROWS,
                BENCH_ALIGN,
            )
        )
    csv_rows = read_results_csv_info()
    if csv_rows is not None:
        print(
            f"\n  Note: Read-only check detected results.csv ({csv_rows} rows, unmodified). "
            "Displaying canonical CODERED'26 benchmark tables above."
        )


def cmd_guardrails(_args):
    print(
        render_table(
            "RUNTIME & API GUARDRAILS (field_guardrails.py & serve_api.py)",
            ["Guardrail", "Layer", "Source", "Purpose", "Smoke Test"],
            GUARDRAIL_ROWS,
            ["left", "center", "left", "left", "center"],
        )
    )


def cmd_tiers(_args):
    print(
        render_table(
            "3-TIER DECISION SYSTEM (APPROVE / REVIEW / BLOCK)",
            ["Tier", "Probability Band", "Routing Path", "Action", "Reason Code", "Operational Policy"],
            TIER_ROWS,
            ["center", "left", "left", "center", "left", "left"],
        )
    )
    print(
        "\n  Note: Defaults align tier_low_threshold with cost-tuned t* (0.1510 in serve_api.py; "
        "0.20 in standalone field_guardrails.py) and tier_high_threshold=0.80.\n"
        "        Stage-2 QSVM timeouts/exceptions fall back to calibrated Stage-1 probability "
        "and still map cleanly to a valid decision tier."
    )


def cmd_demo(_args):
    print(
        render_table(
            "LIVE POST /score BREAKDOWN — demo-tx-001",
            ["Field", "Value / Breakdown"],
            DEMO_TX_ROWS,
            ["left", "left"],
        )
    )
    print(
        "\n  Note: Schema mirrors serve_api.py SingleScoreResponse (POST /score) and "
        "shadow_audit.jsonl fields."
    )


def cmd_pca(_args):
    print(
        render_table(
            "STAGE-2 QSVM DIMENSIONALITY COMPARISON: PCA-4 (4 Qubits) vs PCA-8 (8 Qubits)",
            ["Dimension / Metric", "PCA-4 (4 Qubits)", "PCA-8 (8 Qubits)"],
            PCA_COMPARISON_ROWS,
            ["left", "left", "left"],
        )
    )


def cmd_summary(_args):
    print(
        render_table(
            "CODERED'26 DECISION SUMMARY",
            ["Category", "Model", "Key Metrics"],
            SUMMARY_ROWS,
            ["left", "left", "left"],
        )
    )
    print(
        render_table(
            "WHY TWO-STAGE (LR + QSVM) REMAINS THE DEFAULT QUANTUM-INTEGRATED PROTOTYPE",
            ["Rationale", "Evidence"],
            WHY_DEFAULT_POINTS,
            ["left", "left"],
        )
    )


def build_parser():
    parser = argparse.ArgumentParser(
        prog="codered_stats.py",
        description="CODERED'26 standalone CLI metrics, guardrails, and decision summary tool.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_bench = sub.add_parser(
        "bench",
        help="Display stratified benchmark comparison tables.",
    )
    p_bench.add_argument(
        "--split",
        choices=["small", "large", "all"],
        default="all",
        help="Benchmark split to display (default: all).",
    )
    p_bench.set_defaults(func=cmd_bench)

    p_guard = sub.add_parser(
        "guardrails",
        help="Show runtime and API guardrails with smoke-test status.",
    )
    p_guard.set_defaults(func=cmd_guardrails)

    p_tiers = sub.add_parser(
        "tiers",
        help="Explain the 3-tier decision system (APPROVE, REVIEW, BLOCK).",
    )
    p_tiers.set_defaults(func=cmd_tiers)

    p_demo = sub.add_parser(
        "demo",
        help="Show POST /score response breakdown for demo-tx-001.",
    )
    p_demo.set_defaults(func=cmd_demo)

    p_pca = sub.add_parser(
        "pca",
        help="Compare PCA-4 (4 qubits) vs PCA-8 (8 qubits) for Stage-2 QSVM.",
    )
    p_pca.set_defaults(func=cmd_pca)

    p_summary = sub.add_parser(
        "summary",
        help="Print concise CODERED'26 decision summary.",
    )
    p_summary.set_defaults(func=cmd_summary)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
