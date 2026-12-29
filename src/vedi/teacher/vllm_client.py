"""Teacher serving and content-addressed request cache (Section 3.2, Appendix A.2).

Two backends behind one interface:

- `VLLMOfflineTeacher` drives `vllm.LLM` in-process for offline/single-node serving.
- `HTTPTeacher` queries an OpenAI-compatible `/v1/chat/completions` endpoint
  (optionally reading `OPENAI_API_KEY` from the environment; never hardcoded).

Replies are keyed by `RepairRequest.request_hash(decoding)` so collection rounds
are deterministically resumable.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Protocol, Sequence

from .prompts import RepairRequest

#: Default teacher decoding config (Appendix A.2). One request per failing
#: draft, `n` candidates per request.
#:
#: `n` is the candidate count, issued as `n` logical `n=1` requests with
#: distinct content-addressed seeds batched into one `chat` call (vLLM applies
#: a single request seed across all `n` completions otherwise). See `SEED_NOTE`.
DEFAULT_DECODING: dict[str, Any] = {
    "model": "Qwen/Qwen2.5-Coder-32B-Instruct",
    "dtype": "bfloat16",
    "temperature": 0.6,
    "top_p": 0.95,
    "n": 4,
    "max_tokens": 768,
}

#: What the recorded seed does and does not buy. Stated here so it travels with
#: every artifact instead of living only in a commit message.
SEED_NOTE = (
    "Each request carries one content-addressed seed derived from its state_id. "
    "The n candidates are issued as n logical n=1 requests, each with its own "
    "content-addressed seed mapped to its candidate_index, all batched into a "
    "single LLM.chat call. Passing a seed does NOT guarantee that a replay "
    "reproduces these outputs: vLLM 0.6.6 has no batch-invariance support "
    "(no env flag, no batch_invariant module), so results depend on how the "
    "online scheduler happened to batch requests. The stored raw teacher "
    "outputs are the authoritative artifacts; the seed is provenance, not a "
    "reproduction guarantee."
)


def candidate_seed(state_id: str, candidate_index: int) -> int:
    """Content-addressed seed for one candidate of one state.

    Reproducible from the frozen repair set alone -- independent of shard count,
    worker count and completion order, the same property `draft_seed` gives
    generation.

    Why per *candidate* rather than per request: vLLM applies a request's seed to
    every sequence it samples, so `SamplingParams(n=4, seed=x)` returns identical
    outputs. Issuing `n` logical `n=1` requests with distinct seeds preserves
    candidate diversity within one batched call.
    """
    payload = f"teacher-repair|{state_id}|{int(candidate_index)}"
    return int.from_bytes(
        hashlib.sha256(payload.encode("utf-8")).digest()[:4], "big"
    )


@dataclass
class TeacherReply:
    """The n raw candidate texts for one request, plus provenance."""

    request_hash: str
    state_id: str
    task_id: str
    candidates: list[str]
    model: str
    decoding: dict[str, Any]
    served_by: str
    #: Wall-clock and token counts for teacher efficiency accounting.
    latency_seconds: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    from_cache: bool = False
    #: `candidates[i]` is the output with this index. Stored explicitly rather
    #: than left implicit in list order, so a candidate stays identifiable after
    #: the list is filtered, sorted, or partially consumed downstream.
    candidate_indices: list[int] = field(default_factory=list)
    #: `candidate_seeds[i]` produced `candidates[i]`, aligned with
    #: `candidate_indices` (see `SEED_NOTE`).
    candidate_seeds: list[int] = field(default_factory=list)
    #: Everything needed to say what produced these outputs.
    engine: dict[str, Any] = field(default_factory=dict)
    reproducibility: str = ""

    def to_json(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("from_cache", None)
        return payload


class TeacherBackend(Protocol):
    """Anything that can turn a batch of requests into candidate texts."""

    name: str

    def generate(
        self, requests: Sequence[RepairRequest], decoding: dict[str, Any]
    ) -> list[TeacherReply]: ...


# --------------------------------------------------------------------------
# cache
# --------------------------------------------------------------------------


class RepairCache:
    """Content-addressed store of teacher replies.

    Writes are atomic (temp file + `os.replace`) so an interrupted job leaves
    either a complete reply or nothing -- never a truncated JSON that would be
    silently re-read as a valid cached result.
    """

    def __init__(self, root: str | os.PathLike[str]):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0

    def _path(self, request_hash: str) -> Path:
        return self.root / request_hash[:2] / request_hash[2:4] / f"{request_hash}.json"

    def get(self, request_hash: str) -> TeacherReply | None:
        path = self._path(request_hash)
        if not path.is_file():
            self.misses += 1
            return None
        try:
            payload = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            # A corrupt entry is a miss, not a crash: it will be rewritten.
            self.misses += 1
            return None
        self.hits += 1
        return TeacherReply(**payload, from_cache=True)

    def put(self, reply: TeacherReply) -> None:
        path = self._path(reply.request_hash)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(reply.to_json(), ensure_ascii=False, indent=1))
        os.replace(tmp, path)

    @property
    def stats(self) -> dict[str, int]:
        return {"hits": self.hits, "misses": self.misses}


# --------------------------------------------------------------------------
# backends
# --------------------------------------------------------------------------


def _resolve_model_revision(model: str) -> str | None:
    """The HF snapshot commit actually on disk, not the tag that was asked for.

    "Qwen/Qwen2.5-Coder-32B-Instruct" names a moving reference; the commit under
    `snapshots/` is what the weights really are, and that is what belongs in an
    artifact.
    """
    root = Path(
        os.environ.get("HF_HOME") or (Path.home() / ".cache/huggingface")
    ) / "hub" / f"models--{model.replace('/', '--')}" / "snapshots"
    if not root.is_dir():
        return None
    commits = sorted(child.name for child in root.iterdir() if child.is_dir())
    return commits[0] if len(commits) == 1 else ",".join(commits) or None


class VLLMOfflineTeacher:
    """In-process `vllm.LLM` backend.

    `tensor_parallel_size` must divide both the attention-head count and the
    KV-head count of the served model (for Qwen2.5-32B: {1, 2, 4, 8}).
    """

    def __init__(
        self,
        model: str,
        *,
        tensor_parallel_size: int = 1,
        dtype: str = "bfloat16",
        quantization: str | None = None,
        gpu_memory_utilization: float = 0.90,
        max_model_len: int = 8192,
        seed: int = 42,
        **engine_kwargs: Any,
    ):
        from vllm import LLM  # imported lazily: CPU-only tests must not need it

        self._llm = None
        self._llm_kwargs: dict[str, Any] = {}
        self.model = model
        self.quantization = quantization
        self.tensor_parallel_size = tensor_parallel_size
        self.max_model_len = max_model_len
        self.gpu_memory_utilization = gpu_memory_utilization
        self.engine_seed = seed
        self.model_revision = _resolve_model_revision(model)
        self.name = (
            f"vllm-offline:{model}"
            f"{':' + quantization if quantization else ':bf16'}"
            f":tp{tensor_parallel_size}"
        )
        # The n candidates of a state share their whole prompt, so prefix
        # caching makes the duplication nearly free. `LLM.__init__` forwards
        # unknown kwargs to `EngineArgs`, so that is where the flag has to be
        # looked for -- checking `LLM.__init__` alone reports False on 0.6.6 and
        # silently leaves the caching off.
        from vllm.engine.arg_utils import EngineArgs

        if "enable_prefix_caching" in inspect.signature(EngineArgs).parameters:
            engine_kwargs.setdefault("enable_prefix_caching", True)
        self.prefix_caching = bool(engine_kwargs.get("enable_prefix_caching"))
        # Deferred: a re-validation pass whose every request is already cached
        # must not spend a GPU and two minutes loading a 32B model it will never
        # call. The engine is built on the first genuine cache miss.
        self._llm_kwargs = dict(
            model=model,
            tensor_parallel_size=tensor_parallel_size,
            dtype=dtype,
            quantization=quantization,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            seed=seed,
            **engine_kwargs,
        )

    @property
    def llm(self):
        if self._llm is None:
            from vllm import LLM

            self._llm = LLM(**self._llm_kwargs)
        return self._llm

    def generate(
        self, requests: Sequence[RepairRequest], decoding: dict[str, Any]
    ) -> list[TeacherReply]:
        from vllm import SamplingParams

        n = int(decoding["n"])

        # Expand each request into `n` logical n=1 requests, one per candidate
        # seed, and submit them all in ONE chat call. Four sequential calls would
        # serialize what the engine is built to batch; duplicating the prompt is
        # nearly free with prefix caching, since the n copies share every token.
        prompts, params, owners = [], [], []
        for position, request in enumerate(requests):
            messages = request.messages()
            for index in range(n):
                prompts.append(messages)
                params.append(
                    SamplingParams(
                        n=1,
                        temperature=float(decoding["temperature"]),
                        top_p=float(decoding["top_p"]),
                        max_tokens=int(decoding["max_tokens"]),
                        seed=candidate_seed(request.state_id, index),
                    )
                )
                owners.append((position, index))

        started = time.monotonic()
        outputs = self.llm.chat(prompts, params)
        elapsed = time.monotonic() - started
        per_request = elapsed / max(1, len(requests))

        # Regroup by owning request, keyed by candidate_index rather than by
        # arrival order -- the scheduler may finish them out of order.
        grouped: list[dict[int, Any]] = [{} for _ in requests]
        for (position, index), output in zip(owners, outputs):
            grouped[position][index] = output

        replies: list[TeacherReply] = []
        for request, by_index in zip(requests, grouped):
            indices = sorted(by_index)
            texts, completion_tokens, prompt_tokens = [], 0, 0
            for index in indices:
                output = by_index[index]
                sequence = output.outputs[0]
                texts.append(sequence.text)
                completion_tokens += len(sequence.token_ids or [])
                prompt_tokens = len(getattr(output, "prompt_token_ids", []) or [])
            replies.append(
                TeacherReply(
                    request_hash=request.request_hash(decoding),
                    state_id=request.state_id,
                    task_id=request.task_id,
                    candidates=texts,
                    model=self.model,
                    decoding=_canonical(decoding),
                    served_by=self.name,
                    latency_seconds=round(per_request, 3),
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    candidate_indices=indices,
                    candidate_seeds=[
                        candidate_seed(request.state_id, index) for index in indices
                    ],
                    engine=self.engine_provenance(),
                    reproducibility=SEED_NOTE,
                )
            )
        return replies

    def engine_provenance(self) -> dict[str, Any]:
        """Exactly what served these outputs. Recorded per reply."""
        import torch
        import vllm

        device = (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        )
        _ = self._llm  # engine_provenance is only called after a real generate
        return {
            "vllm_version": vllm.__version__,
            "torch_version": torch.__version__,
            "model": self.model,
            "model_revision": self.model_revision,
            "tensor_parallel_size": self.tensor_parallel_size,
            "max_model_len": self.max_model_len,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "dtype": "bfloat16",
            "hardware": device,
            "batch_invariance": "unavailable in vllm 0.6.6",
            "prefix_caching": self.prefix_caching,
            "candidate_issue_mode": "n logical n=1 requests in one chat call",
        }


class HTTPTeacher:
    """OpenAI-compatible `/v1/chat/completions` client."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        timeout: float = 600.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
        self.timeout = timeout
        self.name = f"http:{self.base_url}:{model}"

    def generate(
        self, requests: Sequence[RepairRequest], decoding: dict[str, Any]
    ) -> list[TeacherReply]:
        import requests as http

        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        replies: list[TeacherReply] = []
        for request in requests:
            started = time.monotonic()
            response = http.post(
                f"{self.base_url}/v1/chat/completions",
                headers=headers,
                json={
                    "model": self.model,
                    "messages": request.messages(),
                    "n": int(decoding["n"]),
                    "temperature": float(decoding["temperature"]),
                    "top_p": float(decoding["top_p"]),
                    "max_tokens": int(decoding["max_tokens"]),
                    "seed": int(decoding["seed_family"][0]),
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
            payload = response.json()
            usage = payload.get("usage", {})
            replies.append(
                TeacherReply(
                    request_hash=request.request_hash(decoding),
                    state_id=request.state_id,
                    task_id=request.task_id,
                    candidates=[
                        choice["message"]["content"] for choice in payload["choices"]
                    ],
                    model=self.model,
                    decoding=_canonical(decoding),
                    served_by=self.name,
                    latency_seconds=round(time.monotonic() - started, 3),
                    prompt_tokens=int(usage.get("prompt_tokens", 0)),
                    completion_tokens=int(usage.get("completion_tokens", 0)),
                )
            )
        return replies


def _canonical(decoding: dict[str, Any]) -> dict[str, Any]:
    return {k: decoding[k] for k in sorted(decoding)}


# --------------------------------------------------------------------------
# cached driver
# --------------------------------------------------------------------------


class CachedTeacher:
    """A backend plus its cache. Only genuinely new requests reach the model."""

    def __init__(
        self,
        backend: TeacherBackend,
        cache: RepairCache,
        decoding: dict[str, Any] | None = None,
        *,
        batch_size: int = 32,
    ):
        self.backend = backend
        self.cache = cache
        self.decoding = _canonical(decoding or DEFAULT_DECODING)
        self.batch_size = batch_size

    def __call__(self, requests: Iterable[RepairRequest]) -> list[TeacherReply]:
        """Resolve every request, querying the backend only for new *content*.

        Results are keyed by `request_hash`, not by `state_id`. Two states whose
        rendered prompts are byte-identical -- the same draft failing the same
        way, which happens constantly across a round -- are one teacher request,
        and paying for it twice would be waste. The reply is then re-stamped
        with each requesting state's own ids, so the per-state record stays
        correct; keying by `state_id` instead silently collapsed such states
        onto one record.
        """
        requests = list(requests)
        by_hash: dict[str, TeacherReply] = {}
        pending: dict[str, RepairRequest] = {}

        for request in requests:
            digest = request.request_hash(self.decoding)
            if digest in by_hash or digest in pending:
                continue
            cached = self.cache.get(digest)
            if cached is not None:
                by_hash[digest] = cached
            else:
                pending[digest] = request

        to_query = list(pending.values())
        for start in range(0, len(to_query), self.batch_size):
            chunk = to_query[start : start + self.batch_size]
            for reply in self.backend.generate(chunk, self.decoding):
                self.cache.put(reply)
                by_hash[reply.request_hash] = reply

        # Preserve input order; a state whose backend call produced nothing is a
        # hard error rather than a silent gap.
        ordered: list[TeacherReply] = []
        for request in requests:
            digest = request.request_hash(self.decoding)
            reply = by_hash.get(digest)
            if reply is None:
                raise RuntimeError(
                    f"teacher returned no reply for state {request.state_id} "
                    f"(request {digest[:12]}); refusing to drop it silently."
                )
            ordered.append(
                replace(reply, state_id=request.state_id, task_id=request.task_id)
            )
        return ordered


__all__ = [
    "CachedTeacher",
    "DEFAULT_DECODING",
    "HTTPTeacher",
    "RepairCache",
    "TeacherBackend",
    "TeacherReply",
    "VLLMOfflineTeacher",
]
