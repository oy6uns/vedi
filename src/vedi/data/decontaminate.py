"""Decontaminate the TACO training corpus against the evaluation suites.

Four checks, in increasing cost and decreasing certainty:

1. **normalized exact match** on the problem statement -- the same problem
   reposted, modulo whitespace and markup.
2. **MinHash/LSH** near-duplicate detection over problem-text shingles --
   paraphrases and re-hosted variants.
3. **code token 5-gram containment** between a training problem's reference
   solutions and an evaluation problem's canonical solution -- the case where
   the statements were rewritten but the intended program is the same.
4. **cosine over problem-text vectors** -- produces a *manual review list*, not
   an automatic removal, because this is the check with real false positives
   (two unrelated dynamic-programming statements score highly).

Checks 1-3 remove; check 4 only flags. Removals and their reasons are written to
`artifacts/provenance/decontamination.jsonl`.

What this module deliberately does not do: it reads evaluation
**problem statements and canonical solutions only**. Evaluation *test inputs and
outputs* are never loaded, never used to build a training signal, and no new
problem or development split is derived from evaluation content.

No external near-duplicate dependency: MinHash and the band-LSH index are ~60
lines here, and vendoring the behaviour keeps the thresholds and the hash family
pinned with the rest of the provenance instead of floating with a library
version.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

# --------------------------------------------------------------------------
# thresholds (pinned; recorded in the report)
# --------------------------------------------------------------------------

SHINGLE_SIZE = 5           # word 5-grams over the normalized statement
MINHASH_PERMUTATIONS = 128
LSH_BANDS = 16             # 16 bands x 8 rows; ~0.6 Jaccard knee
JACCARD_THRESHOLD = 0.70
CODE_NGRAM = 5
CODE_CONTAINMENT_THRESHOLD = 0.50
REVIEW_COSINE_THRESHOLD = 0.80

_MERSENNE = (1 << 61) - 1
_MAX32 = (1 << 32) - 1


class Reason:
    EXACT = "exact_match"
    NEAR_DUPLICATE = "minhash_near_duplicate"
    CODE_OVERLAP = "code_ngram_overlap"
    REVIEW = "cosine_review_candidate"


# --------------------------------------------------------------------------
# normalization and shingling
# --------------------------------------------------------------------------

_MARKUP = re.compile(r"(\$+|`+|\*+|_{2,}|<[^>]{1,40}>|\\[a-zA-Z]+)")
_NON_WORD = re.compile(r"[^a-z0-9\s]+")
_WS = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Lowercase, strip LaTeX/markdown noise and punctuation, collapse space.

    Competitive-programming statements are re-hosted across judges with
    different markup for identical prose, so normalization has to remove the
    markup layer or check 1 never fires.
    """
    text = (text or "").lower()
    text = _MARKUP.sub(" ", text)
    text = _NON_WORD.sub(" ", text)
    return _WS.sub(" ", text).strip()


def text_fingerprint(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def shingles(text: str, size: int = SHINGLE_SIZE) -> set[str]:
    words = normalize_text(text).split()
    if len(words) < size:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + size]) for i in range(len(words) - size + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    intersection = len(a & b)
    return intersection / (len(a) + len(b) - intersection)


# --------------------------------------------------------------------------
# MinHash + band LSH
# --------------------------------------------------------------------------


def _permutations(n: int, seed: int = 20260825) -> list[tuple[int, int]]:
    """Deterministic (a, b) coefficient pairs for h(x) = (a*x + b) mod p."""
    rng = _Xorshift(seed)
    return [((rng.next() % (_MERSENNE - 1)) + 1, rng.next() % _MERSENNE) for _ in range(n)]


class _Xorshift:
    """Tiny reproducible PRNG: pinning the permutations pins the whole index."""

    def __init__(self, seed: int):
        self.state = (seed | 1) & 0xFFFFFFFFFFFFFFFF

    def next(self) -> int:
        x = self.state
        x ^= (x << 13) & 0xFFFFFFFFFFFFFFFF
        x ^= x >> 7
        x ^= (x << 17) & 0xFFFFFFFFFFFFFFFF
        self.state = x
        return x


_PERMS = _permutations(MINHASH_PERMUTATIONS)


def minhash(items: Iterable[str]) -> tuple[int, ...]:
    """MinHash signature of a shingle set."""
    signature = [_MERSENNE] * MINHASH_PERMUTATIONS
    empty = True
    for item in items:
        empty = False
        base = struct.unpack("<Q", hashlib.blake2b(item.encode("utf-8"), digest_size=8).digest())[0] % _MERSENNE
        for index, (a, b) in enumerate(_PERMS):
            value = (a * base + b) % _MERSENNE
            if value < signature[index]:
                signature[index] = value
    return tuple(signature) if not empty else tuple([0] * MINHASH_PERMUTATIONS)


class MinHashLSH:
    """Band-partitioned LSH index over MinHash signatures."""

    def __init__(self, bands: int = LSH_BANDS):
        if MINHASH_PERMUTATIONS % bands:
            raise ValueError(
                f"{MINHASH_PERMUTATIONS} permutations do not divide into {bands} bands"
            )
        self.bands = bands
        self.rows = MINHASH_PERMUTATIONS // bands
        self.buckets: list[dict[bytes, list[str]]] = [
            defaultdict(list) for _ in range(bands)
        ]

    def add(self, key: str, signature: Sequence[int]) -> None:
        for band in range(self.bands):
            chunk = signature[band * self.rows : (band + 1) * self.rows]
            digest = hashlib.blake2b(
                b"".join(struct.pack("<Q", v) for v in chunk), digest_size=16
            ).digest()
            self.buckets[band][digest].append(key)

    def query(self, signature: Sequence[int]) -> set[str]:
        hits: set[str] = set()
        for band in range(self.bands):
            chunk = signature[band * self.rows : (band + 1) * self.rows]
            digest = hashlib.blake2b(
                b"".join(struct.pack("<Q", v) for v in chunk), digest_size=16
            ).digest()
            hits.update(self.buckets[band].get(digest, ()))
        return hits


# --------------------------------------------------------------------------
# code n-gram overlap
# --------------------------------------------------------------------------

_CODE_TOKEN = re.compile(r"[A-Za-z_]\w*|\d+|[^\s\w]")
#: Tokens that carry no evidence of shared provenance. Without this, every pair
#: of Python programs shares `import sys / input / split / int / print` n-grams
#: and the check fires on everything.
_BOILERPLATE = frozenset(
    {
        "import",
        "sys",
        "os",
        "input",
        "print",
        "int",
        "str",
        "len",
        "range",
        "for",
        "in",
        "if",
        "else",
        "return",
        "def",
        "self",
        "map",
        "split",
        "strip",
        "readline",
        "stdin",
        "append",
        "main",
        "n",
        "i",
        "j",
    }
)


def code_tokens(code: str) -> list[str]:
    return _CODE_TOKEN.findall(code or "")


def code_ngrams(code: str, size: int = CODE_NGRAM) -> set[str]:
    """Informative code n-grams: drop grams that are entirely boilerplate."""
    tokens = code_tokens(code)
    grams = set()
    for i in range(max(0, len(tokens) - size + 1)):
        window = tokens[i : i + size]
        if all(t.lower() in _BOILERPLATE or not t.isalnum() for t in window):
            continue
        grams.add(" ".join(window))
    return grams


def containment(a: set[str], b: set[str]) -> float:
    """|a ∩ b| / |a| -- asymmetric, which is what "is a copy of" needs.

    Jaccard would under-report a short training solution embedded in a long
    evaluation solution; containment does not.
    """
    if not a:
        return 0.0
    return len(a & b) / len(a)


# --------------------------------------------------------------------------
# cosine review candidates
# --------------------------------------------------------------------------


def _tf_vector(text: str) -> dict[str, float]:
    counts: dict[str, float] = defaultdict(float)
    for word in normalize_text(text).split():
        counts[word] += 1.0
    norm = sum(v * v for v in counts.values()) ** 0.5
    if norm == 0:
        return {}
    return {k: v / norm for k, v in counts.items()}


def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(weight * b.get(word, 0.0) for word, weight in a.items())


# --------------------------------------------------------------------------
# corpus objects
# --------------------------------------------------------------------------


@dataclass
class EvalProblem:
    """An evaluation problem, reduced to what decontamination may read."""

    benchmark: str
    problem_id: str
    statement: str
    canonical_solution: str = ""


@dataclass
class TrainProblem:
    task_id: str
    statement: str
    reference_solutions: list[str] = field(default_factory=list)


@dataclass
class Contamination:
    task_id: str
    reason: str
    benchmark: str
    matched_id: str
    score: float

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DecontaminationResult:
    removed: list[Contamination] = field(default_factory=list)
    review: list[Contamination] = field(default_factory=list)
    n_train: int = 0
    n_eval: int = 0

    @property
    def removed_ids(self) -> set[str]:
        return {c.task_id for c in self.removed}

    def summary(self) -> dict[str, Any]:
        by_reason: dict[str, int] = defaultdict(int)
        by_benchmark: dict[str, int] = defaultdict(int)
        for hit in self.removed:
            by_reason[hit.reason] += 1
            by_benchmark[hit.benchmark] += 1
        return {
            "n_train": self.n_train,
            "n_eval": self.n_eval,
            "n_removed": len(self.removed_ids),
            "n_review_candidates": len(self.review),
            "removed_by_reason": dict(sorted(by_reason.items())),
            "removed_by_benchmark": dict(sorted(by_benchmark.items())),
            "thresholds": {
                "shingle_size": SHINGLE_SIZE,
                "minhash_permutations": MINHASH_PERMUTATIONS,
                "lsh_bands": LSH_BANDS,
                "jaccard_threshold": JACCARD_THRESHOLD,
                "code_ngram": CODE_NGRAM,
                "code_containment_threshold": CODE_CONTAINMENT_THRESHOLD,
                "review_cosine_threshold": REVIEW_COSINE_THRESHOLD,
            },
        }


def decontaminate(
    train: Sequence[TrainProblem],
    evaluation: Sequence[EvalProblem],
    *,
    review_candidates: bool = True,
    progress_every: int = 1000,
) -> DecontaminationResult:
    """Run all four checks. Checks 1-3 remove; check 4 only flags for review.

    Checks 3 and 4 are O(train x eval) -- roughly 21M set intersections and 21M
    sparse dot products for the full corpus -- so progress is reported rather
    than leaving the caller staring at a silent process.
    """
    import time as _time

    started = _time.time()
    result = DecontaminationResult(n_train=len(train), n_eval=len(evaluation))

    # --- index the evaluation side once ---
    exact: dict[str, EvalProblem] = {}
    lsh = MinHashLSH()
    eval_shingles: dict[str, set[str]] = {}
    eval_signatures: dict[str, tuple[int, ...]] = {}
    eval_code: dict[str, set[str]] = {}
    eval_by_key: dict[str, EvalProblem] = {}
    eval_vectors: dict[str, dict[str, float]] = {}

    for problem in evaluation:
        key = f"{problem.benchmark}:{problem.problem_id}"
        eval_by_key[key] = problem
        exact.setdefault(text_fingerprint(problem.statement), problem)
        grams = shingles(problem.statement)
        eval_shingles[key] = grams
        signature = minhash(grams)
        eval_signatures[key] = signature
        lsh.add(key, signature)
        if problem.canonical_solution:
            eval_code[key] = code_ngrams(problem.canonical_solution)
        if review_candidates:
            eval_vectors[key] = _tf_vector(problem.statement)

    for index, problem in enumerate(train, 1):
        if progress_every and index % progress_every == 0:
            rate = index / max(1e-9, _time.time() - started)
            remaining = (len(train) - index) / max(1e-9, rate)
            print(
                f"[decon] {index}/{len(train)} scanned, "
                f"{len(result.removed)} removed, {len(result.review)} flagged, "
                f"{rate:.0f}/s, ~{remaining/60:.1f} min left",
                flush=True,
            )
        hit = _first_hit(
            problem,
            exact=exact,
            lsh=lsh,
            eval_shingles=eval_shingles,
            eval_code=eval_code,
            eval_by_key=eval_by_key,
        )
        if hit is not None:
            result.removed.append(hit)
            continue
        if review_candidates:
            flagged = _review_candidate(problem, eval_vectors, eval_by_key)
            if flagged is not None:
                result.review.append(flagged)
    return result


def _first_hit(
    problem: TrainProblem,
    *,
    exact: dict[str, EvalProblem],
    lsh: MinHashLSH,
    eval_shingles: dict[str, set[str]],
    eval_code: dict[str, set[str]],
    eval_by_key: dict[str, EvalProblem],
) -> Contamination | None:
    # 1. exact
    match = exact.get(text_fingerprint(problem.statement))
    if match is not None:
        return Contamination(
            problem.task_id, Reason.EXACT, match.benchmark, match.problem_id, 1.0
        )

    # 2. near-duplicate
    grams = shingles(problem.statement)
    if grams:
        signature = minhash(grams)
        best: tuple[float, str] | None = None
        for key in lsh.query(signature):
            score = jaccard(grams, eval_shingles[key])
            if score >= JACCARD_THRESHOLD and (best is None or score > best[0]):
                best = (score, key)
        if best is not None:
            matched = eval_by_key[best[1]]
            return Contamination(
                problem.task_id,
                Reason.NEAR_DUPLICATE,
                matched.benchmark,
                matched.problem_id,
                round(best[0], 4),
            )

    # 3. code overlap
    for solution in problem.reference_solutions:
        train_grams = code_ngrams(solution)
        if not train_grams:
            continue
        for key, grams_eval in eval_code.items():
            score = containment(train_grams, grams_eval)
            if score >= CODE_CONTAINMENT_THRESHOLD:
                matched = eval_by_key[key]
                return Contamination(
                    problem.task_id,
                    Reason.CODE_OVERLAP,
                    matched.benchmark,
                    matched.problem_id,
                    round(score, 4),
                )
    return None


def _review_candidate(
    problem: TrainProblem,
    eval_vectors: dict[str, dict[str, float]],
    eval_by_key: dict[str, EvalProblem],
) -> Contamination | None:
    vector = _tf_vector(problem.statement)
    if not vector:
        return None
    best_score, best_key = 0.0, ""
    for key, other in eval_vectors.items():
        score = cosine(vector, other)
        if score > best_score:
            best_score, best_key = score, key
    if best_score >= REVIEW_COSINE_THRESHOLD and best_key:
        matched = eval_by_key[best_key]
        return Contamination(
            problem.task_id,
            Reason.REVIEW,
            matched.benchmark,
            matched.problem_id,
            round(best_score, 4),
        )
    return None


def write_report(
    result: DecontaminationResult,
    provenance_path: str | Path,
    review_path: str | Path | None = None,
    summary_path: str | Path | None = None,
) -> None:
    """Write removals, the review list, and the summary."""
    provenance_path = Path(provenance_path)
    provenance_path.parent.mkdir(parents=True, exist_ok=True)
    with provenance_path.open("w") as handle:
        for hit in result.removed:
            handle.write(json.dumps(hit.to_json(), ensure_ascii=False) + "\n")
    if review_path is not None:
        review_path = Path(review_path)
        review_path.parent.mkdir(parents=True, exist_ok=True)
        with review_path.open("w") as handle:
            for hit in result.review:
                handle.write(json.dumps(hit.to_json(), ensure_ascii=False) + "\n")
    if summary_path is not None:
        summary_path = Path(summary_path)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(result.summary(), indent=2))


__all__ = [
    "CODE_CONTAINMENT_THRESHOLD",
    "Contamination",
    "DecontaminationResult",
    "EvalProblem",
    "JACCARD_THRESHOLD",
    "MinHashLSH",
    "Reason",
    "TrainProblem",
    "code_ngrams",
    "containment",
    "cosine",
    "decontaminate",
    "jaccard",
    "minhash",
    "normalize_text",
    "shingles",
    "text_fingerprint",
    "write_report",
]
