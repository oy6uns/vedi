"""Load evaluation problem statements for decontamination only (Appendix A.1).

Each loader returns `EvalProblem`s carrying **statement and canonical solution
only**. Test inputs and expected outputs are never read here, and nothing in
this module may be imported by the training pipeline -- its sole consumer is
`scripts/01b_decontaminate.py`.

Evaluation test content is never used to build a training signal, and no new
problem or development split is derived from it. Reading the problem statements
is solely used to remove overlapping training problems.

Benchmarks not yet pinned (LiveCodeBench, BigCodeBench-Hard) raise a clear
error rather than being silently skipped: a decontamination run that quietly
omits a benchmark would produce a corpus that looks clean and is not.
"""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path
from typing import Callable, Iterable

from .decontaminate import EvalProblem


class BenchmarkNotAvailable(RuntimeError):
    """A required evaluation benchmark has not been pinned/downloaded yet."""


def _snapshot_roots(
    explicit: str | None, cache_name: str, revision: str
) -> list[str]:
    """Resolve a pinned HF snapshot directory, or an explicit override."""
    if explicit:
        return [explicit] if Path(explicit).exists() else []
    hf_home = os.environ.get("HF_HOME") or str(Path.home() / ".cache/huggingface")
    exact = Path(hf_home) / "hub" / cache_name / "snapshots" / revision
    if exact.is_dir():
        return [str(exact)]
    # The cache stores snapshots by commit; refuse a different revision rather
    # than silently decontaminating against the wrong data.
    return []


def load_humaneval(split: str = "test") -> list[EvalProblem]:
    """HumanEval and HumanEval+ share prompts, so one pass covers both."""
    from datasets import load_dataset

    rows = load_dataset("openai/openai_humaneval", split=split)
    out = []
    for row in rows:
        out.append(
            EvalProblem(
                benchmark="humaneval",
                problem_id=row["task_id"],
                statement=row["prompt"],
                canonical_solution=row.get("canonical_solution") or "",
            )
        )
    return out


def load_mbpp_plus(split: str = "test") -> list[EvalProblem]:
    from datasets import load_dataset

    rows = load_dataset("evalplus/mbppplus", split=split)
    out = []
    for row in rows:
        out.append(
            EvalProblem(
                benchmark="mbpp_plus",
                problem_id=str(row.get("task_id")),
                statement=row.get("prompt") or row.get("text") or "",
                canonical_solution=row.get("code") or "",
            )
        )
    return out


def load_taco_test(parquet_glob: str) -> list[EvalProblem]:
    """TACO's official test split (held-out evaluation benchmark).

    Train/test overlap inside one dataset is the most likely contamination
    source of all, and the easiest to overlook.
    """
    import pyarrow.parquet as pq

    paths = sorted(glob.glob(parquet_glob))
    if not paths:
        raise BenchmarkNotAvailable(f"no TACO test parquet matched {parquet_glob!r}")
    out = []
    for shard, path in enumerate(paths):
        parquet = pq.ParquetFile(path)
        index = 0
        for batch in parquet.iter_batches(batch_size=256):
            for row in batch.to_pylist():
                solutions = []
                raw = row.get("solutions")
                if raw:
                    try:
                        parsed = json.loads(raw)
                        if isinstance(parsed, list):
                            solutions = [s for s in parsed if isinstance(s, str)][:2]
                    except json.JSONDecodeError:
                        pass
                out.append(
                    EvalProblem(
                        benchmark="taco_test",
                        problem_id=f"taco/test/{shard:02d}/{index:06d}",
                        statement=row.get("question") or "",
                        canonical_solution=solutions[0] if solutions else "",
                    )
                )
                index += 1
    return out


#: Pinned LiveCodeBench snapshot. `code_generation_lite`
#: has a single `main` branch and no tags, so the dataset commit is the pin.
#: The complete snapshot is 1,055 problems across release_v1..v6 (test.jsonl ..
#: test6.jsonl), with contest dates spanning 2023-05-07 .. 2025-04-06.
LIVECODEBENCH_DATASET = "livecodebench/code_generation_lite"
LIVECODEBENCH_REVISION = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
LIVECODEBENCH_REPO_COMMIT = "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24"
LIVECODEBENCH_RELEASE_FILES = (
    "test.jsonl", "test2.jsonl", "test3.jsonl",
    "test4.jsonl", "test5.jsonl", "test6.jsonl",
)
#: The latest release, kept for the secondary per-release analysis.
LIVECODEBENCH_LATEST_RELEASE = "test6.jsonl"


def load_livecodebench(snapshot_dir: str | None = None) -> list[EvalProblem]:
    """The complete pinned LiveCodeBench snapshot: all 1,055 problems.

    Only `question_content` and the release/date metadata are read. Test cases
    (`public_test_cases`, `private_test_cases`) are never loaded -- evaluation
    test content is never accessed, and decontamination needs only the statement.
    """
    roots = _snapshot_roots(
        snapshot_dir, "datasets--livecodebench--code_generation_lite",
        LIVECODEBENCH_REVISION,
    )
    problems: list[EvalProblem] = []
    for root in roots:
        for name in LIVECODEBENCH_RELEASE_FILES:
            path = Path(root) / name
            if not path.is_file():
                continue
            release = name.replace(".jsonl", "").replace("test", "release_v")
            release = "release_v1" if release == "release_v" else release
            with open(path, encoding="utf-8", newline="") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    problems.append(
                        EvalProblem(
                            benchmark="livecodebench",
                            problem_id=f"{release}/{row.get('question_id')}",
                            statement=row.get("question_content") or "",
                            canonical_solution="",
                        )
                    )
    if not problems:
        raise BenchmarkNotAvailable(
            "LiveCodeBench snapshot not found. Expected the pinned revision "
            f"{LIVECODEBENCH_REVISION} in the HF cache, or --livecodebench-dir."
        )
    return problems


#: Pinned BigCodeBench-Hard snapshot. The dataset ships
#: every version as its own parquet, so the version file is part of the pin.
BIGCODEBENCH_DATASET = "bigcode/bigcodebench-hard"
BIGCODEBENCH_REVISION = "298d2cc7b96612e15e47313c3603ee124cee0c1f"
BIGCODEBENCH_REPO_COMMIT = "09dd993f46c3fbf3a799465bb96d524edcb0b199"
BIGCODEBENCH_VERSION = "v0.1.4"


def load_bigcodebench(snapshot_dir: str | None = None) -> list[EvalProblem]:
    """BigCodeBench-Hard at the pinned version (148 problems)."""
    import pyarrow.parquet as pq

    roots = _snapshot_roots(
        snapshot_dir, "datasets--bigcode--bigcodebench-hard", BIGCODEBENCH_REVISION
    )
    problems: list[EvalProblem] = []
    for root in roots:
        for path in sorted(
            Path(root).glob(f"data/{BIGCODEBENCH_VERSION}-*.parquet")
        ):
            for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
                for row in batch.to_pylist():
                    problems.append(
                        EvalProblem(
                            benchmark="bigcodebench_hard",
                            problem_id=str(row.get("task_id")),
                            # `instruct_prompt` is the natural-language form; the
                            # docstring-style `complete_prompt` is appended so a
                            # rewritten statement still matches on either.
                            statement=" ".join(
                                filter(None, [row.get("instruct_prompt"),
                                              row.get("complete_prompt")])
                            ),
                            canonical_solution=row.get("canonical_solution") or "",
                        )
                    )
    if not problems:
        raise BenchmarkNotAvailable(
            "BigCodeBench-Hard snapshot not found. Expected the pinned revision "
            f"{BIGCODEBENCH_REVISION} in the HF cache, or --bigcodebench-dir."
        )
    return problems


#: The full held-out evaluation set. `required=True` benchmarks must load or the
#: run aborts.
BENCHMARKS: dict[str, dict] = {
    "humaneval": {"required": True},
    "mbpp_plus": {"required": True},
    "taco_test": {"required": True},
    "livecodebench": {"required": True},
    "bigcodebench_hard": {"required": True},
}

#: Everything that identifies the evaluation side of a decontamination run.
EVAL_SNAPSHOT_PINS = {
    "humaneval": {"dataset": "openai/openai_humaneval"},
    "mbpp_plus": {"dataset": "evalplus/mbppplus"},
    "taco_test": {"dataset": "BAAI/TACO", "split": "test"},
    "livecodebench": {
        "dataset": LIVECODEBENCH_DATASET,
        "dataset_revision": LIVECODEBENCH_REVISION,
        "repo_commit": LIVECODEBENCH_REPO_COMMIT,
        "releases": list(LIVECODEBENCH_RELEASE_FILES),
        "n_problems": 1055,
        "contest_date_range": "2023-05-07 .. 2025-04-06",
    },
    "bigcodebench_hard": {
        "dataset": BIGCODEBENCH_DATASET,
        "dataset_revision": BIGCODEBENCH_REVISION,
        "repo_commit": BIGCODEBENCH_REPO_COMMIT,
        "version": BIGCODEBENCH_VERSION,
        "n_problems": 148,
    },
}


__all__ = [
    "BENCHMARKS",
    "EVAL_SNAPSHOT_PINS",
    "BenchmarkNotAvailable",
    "load_bigcodebench",
    "load_humaneval",
    "load_livecodebench",
    "load_mbpp_plus",
    "load_taco_test",
]
