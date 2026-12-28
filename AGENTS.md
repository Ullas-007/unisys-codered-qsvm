---
description: Always display a permanent per-step token usage counter in every user-facing response.
---

# Permanent Per-Step Token Counter Rule

At the end of **every** user-facing response, you MUST include a **Permanent Per-Step Token Counter** Markdown table showing the exact tokens consumed by each model step (`PLANNER_RESPONSE`) in the active conversation, extracted from `<appDataDir>\brain\<conversation-id>\.system_generated\logs\transcript.jsonl` (or by running `scripts/token_counter.py --conversation-id <conversation-id>` when present).

## Required Columns

Render the table with:
- **Step (`step_index`)**: The step index recorded in `transcript.jsonl`.
- **Action / Phase**: Concise 3–8 word summary of what that step did.
- **Fresh Input**: `input_tokens`
- **Cache Read**: `cache_read_tokens`
- **Output**: `output_tokens`
- **Step Total**: `input_tokens + cache_read_tokens + output_tokens`
- **Fresh + Out**: `input_tokens + output_tokens` (uncached tokens)
- **Cumulative Total**: Running session sum of `Step Total`, plus a **Total** summary row at the bottom.
