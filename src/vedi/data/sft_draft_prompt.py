"""Prompt construction for the Repair SFT + Draft baseline (Appendix E.2).

The canonical generation prompt ends with an opened ```python fence; the
candidate solution block is inserted before it without any execution feedback.
"""
from __future__ import annotations

FENCE = "```python"

TEMPLATE_TAIL = (
    "# Candidate solution\n"
    "```python\n"
    "{draft}\n"
    "```\n\n"
    "# Task\n"
    "Revise the candidate solution into a complete correct program that "
    "solves the problem above. If the candidate is already correct, "
    "reproduce it. Write only the program.\n\n"
    "```python"
)


def build_sft_draft_prompt(prompt: str, draft: str) -> str:
    if not prompt.rstrip().endswith(FENCE):
        raise ValueError("canonical prompt does not end with the opened fence")
    head = prompt.rstrip()[: -len(FENCE)].rstrip() + "\n\n"
    return head + TEMPLATE_TAIL.format(draft=draft.rstrip())
