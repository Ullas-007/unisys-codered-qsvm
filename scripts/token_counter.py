"""Permanent per-step token counter parser for Antigravity conversation transcripts.

Reads ``<appDataDir>\\brain\\<conversation-id>\\.system_generated\\logs\\transcript.jsonl``
and prints an aligned Markdown table showing exact per-step token consumption:
  - Fresh Input Tokens (``input_tokens``)
  - Cache Read Tokens (``cache_read_tokens``)
  - Output Tokens (``output_tokens``)
  - Step Total Tokens (``input + cache_read + output``)
  - Uncached Tokens (``input + output``)
  - Cumulative Session Totals
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


def find_latest_transcript(brain_dir: Path | None = None) -> Path:
    """Locate the most recently modified conversation transcript.jsonl."""
    if brain_dir is None:
        home = Path(os.path.expanduser("~"))
        brain_dir = home / ".gemini" / "antigravity" / "brain"

    candidates = list(brain_dir.glob("*/.system_generated/logs/transcript.jsonl"))
    if not candidates:
        raise FileNotFoundError(f"No transcript.jsonl found under {brain_dir}")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _summarize_step_action(record: dict[str, Any]) -> str:
    """Create a short human-readable summary of a PLANNER_RESPONSE step."""
    tool_calls = record.get("tool_calls") or []
    if tool_calls:
        names: list[str] = []
        for tc in tool_calls:
            name = str(tc.get("name", "tool"))
            args = tc.get("args") or {}
            if name == "update_focus" and "focus" in args:
                focus_str = str(args["focus"]).strip('"')
                return focus_str[:58]
            if name not in names:
                names.append(name)
        joined = ", ".join(f"`{n}`" for n in names[:3])
        extra = f" (+{len(names) - 3})" if len(names) > 3 else ""
        return f"Tools: {joined}{extra}"

    content = str(record.get("content") or "").strip().splitlines()
    if content:
        first_line = content[0].replace("|", "/").strip()
        return (first_line[:52] + "...") if len(first_line) > 55 else first_line
    return "User-facing reply"


def parse_transcript_tokens(transcript_path: Path) -> list[dict[str, Any]]:
    """Extract per-step token telemetry from transcript.jsonl."""
    steps: list[dict[str, Any]] = []
    cum_total = 0
    cum_uncached = 0

    with transcript_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            if rec.get("type") != "PLANNER_RESPONSE":
                continue
            if (
                "input_tokens" not in rec
                and "output_tokens" not in rec
                and "cache_read_tokens" not in rec
            ):
                continue

            inp = int(rec.get("input_tokens") or 0)
            cache = int(rec.get("cache_read_tokens") or 0)
            out = int(rec.get("output_tokens") or 0)
            step_tot = inp + cache + out
            uncached = inp + out
            cum_total += step_tot
            cum_uncached += uncached

            steps.append(
                {
                    "step_index": int(rec.get("step_index", -1)),
                    "created_at": str(rec.get("created_at", "")),
                    "model": str(rec.get("model", "")),
                    "action": _summarize_step_action(rec),
                    "input_tokens": inp,
                    "cache_read_tokens": cache,
                    "output_tokens": out,
                    "step_total": step_tot,
                    "uncached_total": uncached,
                    "cumulative_total": cum_total,
                    "cumulative_uncached": cum_uncached,
                }
            )
    return steps


def format_markdown_ledger(steps: list[dict[str, Any]], transcript_path: Path) -> str:
    """Format parsed step token records into a Markdown table."""
    lines = [
        "### Permanent Per-Step Token Counter",
        "",
        "| Step | Action / Phase | Fresh Input | Cache Read | Output | Step Total | Fresh + Out | Cumulative Total |",
        "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    tot_in = 0
    tot_cache = 0
    tot_out = 0
    for s in steps:
        tot_in += s["input_tokens"]
        tot_cache += s["cache_read_tokens"]
        tot_out += s["output_tokens"]
        lines.append(
            f"| `{s['step_index']}` | {s['action']} | "
            f"{s['input_tokens']:,} | {s['cache_read_tokens']:,} | {s['output_tokens']:,} | "
            f"{s['step_total']:,} | {s['uncached_total']:,} | {s['cumulative_total']:,} |"
        )

    grand_total = tot_in + tot_cache + tot_out
    grand_uncached = tot_in + tot_out
    lines.append(
        f"| **Total** | **{len(steps)} model steps** (`{transcript_path.parent.parent.parent.name[:8]}…`) | "
        f"**{tot_in:,}** | **{tot_cache:,}** | **{tot_out:,}** | "
        f"**{grand_total:,}** | **{grand_uncached:,}** | **{grand_total:,}** |"
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render per-step token counter from transcript.jsonl.")
    parser.add_argument(
        "--transcript",
        type=Path,
        default=None,
        help="Explicit path to transcript.jsonl (defaults to latest active conversation).",
    )
    parser.add_argument(
        "--conversation-id",
        type=str,
        default=None,
        help="Conversation UUID under ~/.gemini/antigravity/brain/<id>.",
    )
    parser.add_argument(
        "--markdown-out",
        type=Path,
        default=None,
        help="Optional output Markdown file path to save the rendered token ledger.",
    )
    args = parser.parse_args()

    if args.transcript is not None:
        t_path = args.transcript
    elif args.conversation_id is not None:
        home = Path(os.path.expanduser("~"))
        t_path = (
            home
            / ".gemini"
            / "antigravity"
            / "brain"
            / args.conversation_id
            / ".system_generated"
            / "logs"
            / "transcript.jsonl"
        )
    else:
        t_path = find_latest_transcript()

    steps = parse_transcript_tokens(t_path)
    md = format_markdown_ledger(steps, t_path)
    print(md)

    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
