"""Root-cause-diversified candidate generation (feasibility probe only).

Why this exists: the frozen R+ pool has a 68% content-tie rate between the
minimum-edit and a uniformly drawn repair, which deleted the statistical power
of the VEDI-Min vs. VEDI-Random comparison. This module implements the established
alternative to raising temperature -- conditioning each candidate on a
*different* hypothesized root cause -- so the probe can measure whether
candidate duplication is a decoding artifact or a property of the repair task.

Grounding. The design follows two 2026 APR systems:

* AgentRepair (arXiv 2506.17208 survey entry; method described in the
  SWE-bench profiling literature) diversifies patches by first asking the
  model for the top-k most likely root causes and then passing each root-cause
  keyword into a separate patch-generation prompt, explicitly contrasted with
  "increas[ing] randomness through parameter adjustments" -- i.e. with our C1.
* PracRepair (arXiv 2606.17612) generates each candidate from a *repair
  hypothesis* consisting of the suspected root cause plus a modification
  suggestion, prepended to the bug context and generation instructions.

Adaptation to this project, stated so the deviation is auditable:

1. The diagnosis is derived from the SAME execution evidence the teacher
   already receives (problem, draft, traceback, failing cases). No new
   privileged information enters, so C0/C1/C2 see identical evidence and the
   comparison stays fair.
2. `SYSTEM_PROMPT` is reused verbatim -- correctness-first, minimality only at
   selection. Only a one-line hypothesis header is prepended to the user
   message, so candidate *quality objective* is unchanged and only the
   *exploration direction* differs.
3. Candidate seeds stay content-addressed, derived from
   `(state_id, root-cause index)`, so a candidate is reproducible from the
   probe manifest alone.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from .prompts import SYSTEM_PROMPT, RepairRequest
from .vllm_client import TeacherReply, candidate_seed

DIAGNOSIS_SYSTEM = (
    "You are an expert Python engineer performing failure diagnosis, not "
    "repair. You will be shown a problem statement, a candidate solution, and "
    "evidence of how it fails."
)

DIAGNOSIS_TASK = (
    "\n\n# Task\n"
    "Do NOT write any code. List the {k} most likely and MOST DIFFERENT root "
    "causes of this failure, one per line, numbered 1..{k}. Each line must be "
    "a single short phrase naming a distinct defect (for example: wrong loop "
    "bound, unhandled empty input, integer division instead of float, output "
    "format mismatch, quadratic algorithm too slow). Two lines must never "
    "describe the same defect. Output only the numbered lines."
)

HYPOTHESIS_HEADER = (
    "# Repair hypothesis\n"
    "Assume the failure is caused by: {cause}\n"
    "Repair the program under this hypothesis. If the hypothesis is wrong, "
    "still return a complete correct program.\n\n"
)

_NUMBERED = re.compile(r"^\s*(\d+)[.)]\s*(.+?)\s*$")


@dataclass
class _Request:
    """Duck-typed stand-in for RepairRequest: what a backend actually reads."""

    state_id: str
    task_id: str
    _messages: list[dict[str, str]]

    def messages(self) -> list[dict[str, str]]:
        return self._messages

    def request_hash(self, decoding: dict[str, Any]) -> str:
        import hashlib
        import json

        payload = json.dumps(
            {"messages": self._messages,
             "decoding": {k: decoding[k] for k in sorted(decoding)}},
            sort_keys=True, ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def parse_root_causes(text: str, k: int) -> list[str]:
    """Numbered lines -> causes. Deduplicates; never invents a cause."""
    causes: list[str] = []
    for line in (text or "").splitlines():
        m = _NUMBERED.match(line)
        if not m:
            continue
        cause = m.group(2).strip().rstrip(".")
        if cause and cause.lower() not in {c.lower() for c in causes}:
            causes.append(cause)
    return causes[:k]


@dataclass
class CachingBackend:
    """`.generate(requests, decoding)` with a content-addressed cache in front.

    Lets the two-stage teacher honour the standing GPU/CPU split: a GPU job
    generates and fills the cache, then a CPU job replays the identical
    requests and validates without a GPU. Mirrors `CachedTeacher`'s
    hash-keyed reuse; without it the diversified path would have to hold the
    GPU through sandbox validation.
    """

    backend: Any
    cache: Any
    batch_size: int = 512
    engine: dict[str, Any] = field(default_factory=dict)

    def generate(self, requests: Sequence[Any],
                 decoding: dict[str, Any]) -> list[TeacherReply]:
        from dataclasses import replace as _replace

        requests = list(requests)
        by_hash: dict[str, TeacherReply] = {}
        pending: dict[str, Any] = {}
        for request in requests:
            digest = request.request_hash(decoding)
            if digest in by_hash or digest in pending:
                continue
            cached = self.cache.get(digest) if self.cache else None
            if cached is not None:
                by_hash[digest] = cached
            else:
                pending[digest] = request
        to_query = list(pending.values())
        for start in range(0, len(to_query), self.batch_size):
            for reply in self.backend.generate(
                to_query[start: start + self.batch_size], decoding
            ):
                if self.cache:
                    self.cache.put(reply)
                by_hash[reply.request_hash] = reply
        ordered = []
        for request in requests:
            reply = by_hash.get(request.request_hash(decoding))
            if reply is None:
                raise RuntimeError(
                    f"no reply for {request.state_id}; refusing to drop it."
                )
            ordered.append(_replace(reply, state_id=request.state_id,
                                    task_id=request.task_id))
        return ordered


@dataclass
class RootCauseDiversifiedTeacher:
    """Two-stage teacher: diagnose once, then repair once per root cause.

    Falls back to the unconditioned prompt for any candidate slot a diagnosis
    did not fill, so a state never silently yields fewer than `n` candidates.
    """

    backend: Any
    decoding: dict[str, Any]
    n: int = 4
    stats: dict[str, int] = field(default_factory=lambda: {
        "states": 0, "diagnosis_calls": 0, "causes_parsed": 0,
        "slots_unconditioned_fallback": 0,
    })

    @property
    def cache(self):
        """The driver reports `teacher.cache.stats`; expose the inner one."""
        return getattr(self.backend, "cache", None)

    def __call__(self, requests: Iterable[RepairRequest]) -> list[TeacherReply]:
        reqs: list[RepairRequest] = list(requests)
        if not reqs:
            return []
        self.stats["states"] += len(reqs)

        # ---- stage 1: diagnosis (one n=1 call per state) ----
        diag_decoding = {**self.decoding, "n": 1}
        diag_reqs = [
            _Request(
                state_id=f"{r.state_id}:diag",
                task_id=r.task_id,
                _messages=[
                    {"role": "system", "content": DIAGNOSIS_SYSTEM},
                    {"role": "user",
                     "content": r.render_user_message()
                     + DIAGNOSIS_TASK.format(k=self.n)},
                ],
            )
            for r in reqs
        ]
        diag_replies = self.backend.generate(diag_reqs, diag_decoding)
        self.stats["diagnosis_calls"] += len(diag_reqs)
        causes: list[list[str]] = []
        for reply in diag_replies:
            got = parse_root_causes(
                reply.candidates[0] if reply.candidates else "", self.n
            )
            self.stats["causes_parsed"] += len(got)
            causes.append(got)

        # ---- stage 2: one conditioned repair per root cause ----
        cond_reqs, owners = [], []
        for position, (req, cause_list) in enumerate(zip(reqs, causes)):
            base_user = req.render_user_message()
            for index in range(self.n):
                if index < len(cause_list):
                    user = HYPOTHESIS_HEADER.format(
                        cause=cause_list[index]) + base_user
                else:
                    user = base_user  # nothing to condition on: base prompt
                    self.stats["slots_unconditioned_fallback"] += 1
                cond_reqs.append(_Request(
                    state_id=f"{req.state_id}:rc{index}",
                    task_id=req.task_id,
                    _messages=[{"role": "system", "content": SYSTEM_PROMPT},
                               {"role": "user", "content": user}],
                ))
                owners.append((position, index))
        cond_replies = self.backend.generate(cond_reqs, {**self.decoding, "n": 1})

        # ---- stitch into one reply per state ----
        out: list[TeacherReply] = []
        for position, req in enumerate(reqs):
            slots = [None] * self.n
            latency = prompt_tok = completion_tok = 0.0
            for (owner_pos, index), reply in zip(owners, cond_replies):
                if owner_pos != position:
                    continue
                slots[index] = (reply.candidates or [""])[0]
                latency += float(getattr(reply, "latency_seconds", 0.0) or 0.0)
                prompt_tok += int(getattr(reply, "prompt_tokens", 0) or 0)
                completion_tok += int(getattr(reply, "completion_tokens", 0) or 0)
            dreply = diag_replies[position]
            prompt_tok += int(getattr(dreply, "prompt_tokens", 0) or 0)
            completion_tok += int(getattr(dreply, "completion_tokens", 0) or 0)
            out.append(TeacherReply(
                request_hash=req.request_hash(self.decoding),
                state_id=req.state_id,
                task_id=req.task_id,
                candidates=[s if s is not None else "" for s in slots],
                model=str(self.decoding.get("model", "")),
                decoding={**self.decoding,
                          "diversification": "root_cause_two_stage",
                          "root_causes": causes[position]},
                served_by="root_cause_diversified",
                latency_seconds=latency,
                prompt_tokens=int(prompt_tok),
                completion_tokens=int(completion_tok),
                candidate_indices=list(range(self.n)),
                candidate_seeds=[candidate_seed(f"{req.state_id}:rc{i}", 0)
                                 for i in range(self.n)],
                engine=getattr(self.backend, "engine", {}) or {},
                reproducibility=(
                    "candidate i is conditioned on root cause i from a single "
                    "diagnosis pass over the same execution evidence; seeds "
                    "are content-addressed on (state_id, rc index)"
                ),
            ))
        return out


__all__ = ["RootCauseDiversifiedTeacher", "parse_root_causes",
           "DIAGNOSIS_SYSTEM", "DIAGNOSIS_TASK", "HYPOTHESIS_HEADER"]
