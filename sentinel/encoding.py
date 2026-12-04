"""Prompt length control: reject over-long prompts, never truncate them silently (FT frozen decision).

A truncated prompt drops the [HIST] and [TASK] sections the model needs, and would change the score without any
warning. Training and serving therefore refuse a prompt longer than the model's sequence length.
"""

from __future__ import annotations

from typing import Dict, List, Sequence


class PromptTooLongError(ValueError):
    """A prompt exceeds the allowed token length. It is rejected, not truncated."""


def token_lengths(tokenizer, prompts: Sequence[str], batch: int = 512) -> List[int]:
    out: List[int] = []
    for i in range(0, len(prompts), batch):
        ids = tokenizer(list(prompts[i:i + batch]), truncation=False)["input_ids"]
        out.extend(len(x) for x in ids)
    return out


def reject_overlength(rows: List[dict], tokenizer, max_length: int, label: str = "rows") -> Dict:
    """Raise PromptTooLongError if any row's prompt exceeds max_length tokens; otherwise return length statistics."""
    lengths = token_lengths(tokenizer, [r["prompt"] for r in rows])
    bad = [(r.get("transaction_id"), n) for r, n in zip(rows, lengths) if n > max_length]
    if bad:
        raise PromptTooLongError(
            f"{len(bad)} of {len(rows)} {label} exceed {max_length} tokens (longest {max(n for _, n in bad)}); "
            f"first: {bad[:3]}. Over-long records are rejected, never truncated.")
    return {"rows": len(rows), "max_tokens": max(lengths) if lengths else 0, "max_length": max_length}
