"""Teacher-solution (from-scratch) requests (Appendix B.4).

Uses the same teacher, decoding settings, and validator as the repair pipeline,
conditioning only on the problem statement, I/O contract, and optional starter
code (no student draft or execution feedback).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from .prompts import _truncate

#: The repair SYSTEM_PROMPT with every sentence about a candidate removed and
#: nothing added. Correctness-first and the I/O sentence are kept verbatim.
SCRATCH_SYSTEM_PROMPT = (
    "You are an expert Python engineer. You will be shown a problem statement.\n\n"
    "Produce a COMPLETE program that correctly solves the stated problem.\n\n"
    "Read the whole problem statement and handle the input and output format it "
    "specifies, including printing the result.\n\n"
    "Do not add comments explaining the solution. Reply with the complete program in "
    "a single ```python code block, and nothing else."
)

#: Same wording the student prompt uses for stdin problems (data/taco.py).
_STDIN_INSTRUCTION = "Read from standard input and write the answer to standard output."


@dataclass(frozen=True)
class ScratchRequest:
    """Everything the teacher sees for a scratch solution. Problem-side fields only."""

    task_id: str
    problem_statement: str
    starter_code: str = ""
    is_call_based: bool = False
    fn_name: str | None = None

    @property
    def state_id(self) -> str:
        # One request per problem: every failure of a task shares its scratch
        # target. The prefix keeps candidate seeds disjoint from repair seeds.
        return f"scratch:{self.task_id}"

    def render_user_message(self) -> str:
        parts = ["# Problem", _truncate(self.problem_statement, 6000), ""]
        if self.is_call_based and self.fn_name:
            # Verbatim the repair prompt's entry-point sentence.
            parts.append(
                f"The entry point must remain a function named `{self.fn_name}` "
                "that returns its answer; do not read stdin."
            )
        else:
            parts.append(_STDIN_INSTRUCTION)
        if self.starter_code.strip():
            parts += ["", "# Starter code", "```python", self.starter_code.rstrip(), "```"]
        parts += ["", "# Task", "Return the complete program in one ```python block."]
        return "\n".join(parts)

    def messages(self) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": SCRATCH_SYSTEM_PROMPT},
            {"role": "user", "content": self.render_user_message()},
        ]

    def request_hash(self, decoding: dict[str, Any]) -> str:
        payload = json.dumps(
            {"messages": self.messages(), "decoding": {k: decoding[k] for k in sorted(decoding)}},
            sort_keys=True, ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def scratch_request_for(problem: dict) -> ScratchRequest:
    """Build the request from a problems.jsonl row. Reads problem fields only."""
    return ScratchRequest(
        task_id=problem["task_id"],
        problem_statement=problem["question"],
        starter_code=problem.get("starter_code") or "",
        is_call_based=bool(problem.get("is_call_based")),
        fn_name=problem.get("fn_name"),
    )


__all__ = ["SCRATCH_SYSTEM_PROMPT", "ScratchRequest", "scratch_request_for"]
