"""Isolated execution of untrusted generated code.

Every candidate program -- student draft, teacher repair, reference solution --
runs in a fresh subprocess with:

- a hard wall-clock deadline enforced by killing the whole process *group*
  (a bare `Popen.kill` leaves grandchildren alive, and generated code that
  forks or spawns a thread pool is common),
- an address-space rlimit, a CPU-time rlimit, and a file-size rlimit,
- no network: `socket` is monkey-patched to raise before user code runs,
- a scratch cwd that is deleted afterwards,
- stdin supplied from the test case and stdout captured, both size-capped.

Two things this module deliberately does *not* do:

- It never swallows an error. A crash, a timeout, or a harness failure produces
  a distinct `Outcome`, and `HARNESS_ERROR` is never scored as a wrong answer
  (silent exceptions and silent sample drops are forbidden).
- It never runs on the login node's shared filesystem root; `run_dir` must be
  on node-local or scratch storage.

Threat model note: this is a research sandbox for code that is *untrusted but
not adversarial* -- benchmark-solution attempts, not exploits. It contains
runaway loops, memory bombs, accidental network calls, and stray file writes.
It is not a security boundary against a determined attacker; that would need
a container or seccomp jail.
"""

from __future__ import annotations

import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Sequence


class Outcome(str, Enum):
    """Disjoint execution result categories (syntax -> runtime -> wrong answer -> pass)."""

    PASS = "pass"
    WRONG_ANSWER = "wrong_answer"
    SYNTAX_ERROR = "syntax_error"
    RUNTIME_ERROR = "runtime_error"
    TIMEOUT = "timeout"
    MEMORY_ERROR = "memory_error"
    HARNESS_ERROR = "harness_error"

    @property
    def is_pass(self) -> bool:
        return self is Outcome.PASS


#: Ordering used by the recovery-transition metric; later is "closer to pass".
OUTCOME_SEVERITY = {
    Outcome.SYNTAX_ERROR: 0,
    Outcome.RUNTIME_ERROR: 1,
    Outcome.MEMORY_ERROR: 1,
    Outcome.TIMEOUT: 1,
    Outcome.WRONG_ANSWER: 2,
    Outcome.PASS: 3,
    Outcome.HARNESS_ERROR: -1,
}

MAX_CAPTURE_BYTES = 1 << 20  # 1 MiB of stdout/stderr per run


#: Filesystems that are not node-local. Membership is decided from /proc/mounts
#: rather than by inspecting path names.
NETWORK_FILESYSTEMS = frozenset(
    {
        "gpfs", "nfs", "nfs3", "nfs4", "lustre", "beegfs", "panfs", "ceph",
        "cifs", "smb3", "fuse.sshfs", "glusterfs", "afs", "9p",
    }
)


def filesystem_type(path: str | os.PathLike[str]) -> str | None:
    """Filesystem type backing `path`, from /proc/mounts. None if unknown.

    Resolves to the longest mount point that prefixes the path, which is how
    the kernel decides too.
    """
    try:
        target = os.path.realpath(path)
        with open("/proc/mounts", "r", encoding="utf-8") as handle:
            entries = [line.split() for line in handle]
    except OSError:
        return None
    best_len, best_type = -1, None
    for entry in entries:
        if len(entry) < 3:
            continue
        mount_point, fs_type = entry[1].replace("\\040", " "), entry[2]
        if target == mount_point or target.startswith(
            mount_point.rstrip("/") + "/"
        ):
            if len(mount_point) > best_len:
                best_len, best_type = len(mount_point), fs_type
    return best_type


def is_node_local(path: str | os.PathLike[str]) -> bool:
    """True when `path` is backed by node-local storage.

    An unknown filesystem type is treated as *not* node-local. Guessing "local"
    for something we could not identify is the wrong default: the cost of a
    false negative is a slower sandbox, the cost of a false positive is
    spurious timeouts scored as failed tests.
    """
    fs_type = filesystem_type(path)
    return fs_type is not None and fs_type not in NETWORK_FILESYSTEMS


class SharedFilesystemSandbox(RuntimeError):
    """Raised when a sandbox root would sit on a shared filesystem."""


def assert_node_local(path: str | os.PathLike[str]) -> None:
    """Fail closed when a sandbox root is not node-local."""
    if not is_node_local(path):
        observed = filesystem_type(path) or "an unidentifiable filesystem"
        raise SharedFilesystemSandbox(
            f"sandbox root {path!s} is on {observed}, which is not "
            "node-local. Running "
            "sandboxes there puts four metadata round-trips per test on a "
            "cluster-wide filesystem, and the latency lands inside the "
            "wall-clock deadline -- fast programs get killed as timeouts and "
            "recorded as failures. Point TMPDIR at node-local storage."
        )


def node_local_root() -> str:
    """A node-local directory for sandbox scratch, never a shared filesystem.

    Every invocation creates a directory, writes a script, spawns a process and
    deletes the directory. On GPFS that is four metadata round-trips per test
    across a cluster-wide filesystem; with dozens of workers the latency lands
    inside the sandbox's *wall-clock* deadline, so a program that runs in 40 ms
    can be killed as a "timeout" and scored as a failed test. Node-local
    storage keeps that traffic off the shared filesystem entirely.

    A candidate from the environment is *verified* rather than trusted so a
    network-backed `$TMPDIR` never silently defeats node-local execution.

    Only the structured `RunResult` leaves the sandbox -- the working directory
    is deleted and nothing is copied back from it.
    """
    for var in ("SLURM_TMPDIR", "TMPDIR"):
        value = os.environ.get(var)
        if value and os.path.isdir(value) and is_node_local(value):
            return value
    return "/tmp"

#: Prelude injected ahead of the candidate program. Blocks network access and
#: the interactive-input hang, and makes recursion-heavy solutions viable
#: (competitive-programming code routinely needs a raised recursion limit).
_PRELUDE = """\
import sys as _sys, os as _os
_sys.setrecursionlimit(30000)
# TACO has big-integer problems; without this a correct solution dies on
# `int(input())` with the 4300-digit conversion cap CPython added in 3.10.7.
if hasattr(_sys, "set_int_max_str_digits"):
    _sys.set_int_max_str_digits(0)
try:
    import socket as _socket
    def _blocked(*_a, **_k):
        raise OSError("network access is blocked in the VEDI sandbox")
    _socket.socket = _blocked
    _socket.create_connection = _blocked
    _socket.socketpair = _blocked
    _socket.getaddrinfo = _blocked
except Exception:
    pass
_os.environ["VEDI_SANDBOX"] = "1"
"""


@dataclass
class RunResult:
    """One execution of one program against one test case."""

    outcome: Outcome
    returncode: int | None
    stdout: str
    stderr: str
    wall_seconds: float
    #: Free-form detail for HARNESS_ERROR; never used for scoring.
    harness_detail: str | None = None

    @property
    def traceback_tail(self) -> str:
        """Last few stderr lines -- the traceback the teacher prompt gets."""
        lines = [line for line in self.stderr.splitlines() if line.strip()]
        return "\n".join(lines[-12:])


@dataclass
class Limits:
    timeout_seconds: float = 10.0
    #: Address-space cap. Generated code that allocates past this raises
    #: MemoryError rather than triggering the node's OOM killer.
    memory_bytes: int = 4 << 30
    #: CPU-time rlimit, a backstop for a process that ignores SIGKILL timing.
    cpu_seconds: int | None = None
    max_output_bytes: int = 1 << 26  # 64 MiB file-size rlimit

    def cpu_limit(self) -> int:
        if self.cpu_seconds is not None:
            return int(self.cpu_seconds)
        return max(1, int(self.timeout_seconds) + 1)


def _child_setup(limits: Limits) -> None:
    """Runs in the forked child before exec. Must not raise on the parent side."""
    os.setsid()  # own process group, so a timeout kill reaches grandchildren
    resource.setrlimit(
        resource.RLIMIT_AS, (limits.memory_bytes, limits.memory_bytes)
    )
    cpu = limits.cpu_limit()
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    resource.setrlimit(
        resource.RLIMIT_FSIZE, (limits.max_output_bytes, limits.max_output_bytes)
    )
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _classify(returncode: int, stderr: str) -> Outcome:
    if returncode == 0:
        return Outcome.PASS  # provisional; the caller compares output
    if "SyntaxError" in stderr or "IndentationError" in stderr or "TabError" in stderr:
        return Outcome.SYNTAX_ERROR
    if "MemoryError" in stderr or returncode == -signal.SIGSEGV:
        return Outcome.MEMORY_ERROR
    if returncode in (-signal.SIGXCPU, -signal.SIGKILL):
        return Outcome.TIMEOUT
    return Outcome.RUNTIME_ERROR


def run_program(
    code: str,
    *,
    stdin: str = "",
    limits: Limits | None = None,
    run_root: str | os.PathLike[str] | None = None,
    python_executable: str | None = None,
) -> RunResult:
    """Execute `code` once with `stdin`, under `limits`, in a throwaway cwd."""
    limits = limits or Limits()
    run_root = (
        run_root
        or os.environ.get("VEDI_SANDBOX_ROOT")
        or node_local_root()
    )
    Path(run_root).mkdir(parents=True, exist_ok=True)
    workdir = tempfile.mkdtemp(prefix="vedi_sbx_", dir=str(run_root))
    script = Path(workdir) / "candidate.py"
    try:
        script.write_text(_PRELUDE + code, encoding="utf-8")
    except OSError as exc:
        shutil.rmtree(workdir, ignore_errors=True)
        return RunResult(
            Outcome.HARNESS_ERROR, None, "", "", 0.0, f"cannot write script: {exc}"
        )

    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": workdir,
        "TMPDIR": workdir,
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "LC_ALL": "C.UTF-8",
        "LANG": "C.UTF-8",
    }

    start = time.monotonic()
    proc = None
    try:
        proc = subprocess.Popen(
            [python_executable or sys.executable, "-I", "-S", str(script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=workdir,
            env=env,
            preexec_fn=lambda: _child_setup(limits),
            close_fds=True,
        )
    except OSError as exc:
        shutil.rmtree(workdir, ignore_errors=True)
        return RunResult(
            Outcome.HARNESS_ERROR, None, "", "", 0.0, f"spawn failed: {exc}"
        )

    timed_out = False
    try:
        out_b, err_b = proc.communicate(
            input=stdin.encode("utf-8"), timeout=limits.timeout_seconds
        )
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_group(proc)
        try:
            out_b, err_b = proc.communicate(timeout=10)
        except Exception:
            out_b, err_b = b"", b""
    except (BrokenPipeError, OSError) as exc:
        _kill_group(proc)
        shutil.rmtree(workdir, ignore_errors=True)
        return RunResult(
            Outcome.HARNESS_ERROR,
            proc.returncode,
            "",
            "",
            time.monotonic() - start,
            f"communicate failed: {exc}",
        )
    finally:
        if proc.poll() is None:
            _kill_group(proc)
        shutil.rmtree(workdir, ignore_errors=True)

    wall = time.monotonic() - start
    stdout = out_b[:MAX_CAPTURE_BYTES].decode("utf-8", errors="replace")
    stderr = err_b[:MAX_CAPTURE_BYTES].decode("utf-8", errors="replace")
    returncode = proc.returncode if proc.returncode is not None else -signal.SIGKILL

    if timed_out:
        return RunResult(Outcome.TIMEOUT, returncode, stdout, stderr, wall)
    return RunResult(_classify(returncode, stderr), returncode, stdout, stderr, wall)


def _kill_group(proc: subprocess.Popen) -> None:
    """SIGKILL the child's whole process group; never raise."""
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except Exception:
            pass


# --------------------------------------------------------------------------
# stdin/stdout test-case evaluation (TACO's format)
# --------------------------------------------------------------------------


def normalize_output(text: str) -> str:
    """TACO/competitive-programming output comparison.

    Trailing whitespace per line and trailing blank lines are insignificant;
    intra-line spacing is not. This is the standard `diff -bB`-style judge and
    matches TACO's own evaluator behavior for non-special-judge problems.
    """
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").split("\n")]
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines)


class JudgeKind(str, Enum):
    """How a problem's output is compared.

    `FLOAT_TOLERANCE` is the one special judge we support. It is assigned per
    problem during filtering, and only when a *reference solution* demonstrably
    passes under it while failing exact match. The assignment is frozen in the
    manifest and applied identically at collection, teacher validation, and
    evaluation.
    """

    EXACT = "exact"
    FLOAT_TOLERANCE = "float_tolerance"


#: Codeforces-style default: 1e-6 relative or absolute.
FLOAT_REL_TOL = 1e-6
FLOAT_ABS_TOL = 1e-6


def _tokens(text: str) -> list[str]:
    return normalize_output(text).split()


def outputs_match(
    expected: str,
    actual: str,
    judge: JudgeKind = JudgeKind.EXACT,
) -> bool:
    """Compare a program's stdout against the expected output under `judge`."""
    if normalize_output(expected) == normalize_output(actual):
        return True
    if judge is JudgeKind.EXACT:
        return False

    expected_tokens, actual_tokens = _tokens(expected), _tokens(actual)
    if len(expected_tokens) != len(actual_tokens):
        return False
    for want, got in zip(expected_tokens, actual_tokens):
        if want == got:
            continue
        try:
            want_f, got_f = float(want), float(got)
        except ValueError:
            return False
        if want_f != want_f or got_f != got_f:  # NaN never matches
            return False
        delta = abs(want_f - got_f)
        if delta > FLOAT_ABS_TOL and delta > FLOAT_REL_TOL * max(
            abs(want_f), abs(got_f)
        ):
            return False
    return True


@dataclass
class TestCase:
    __test__ = False  # not a pytest class despite the name

    stdin: str
    expected_stdout: str


@dataclass
class EvalReport:
    """Result of running one program against a whole test suite."""

    outcome: Outcome
    n_tests: int
    n_passed: int
    #: Index of the first failing test, or None when all passed.
    first_failure: int | None = None
    #: Populated for the first failure only -- this is the privileged
    #: information `xi` the teacher is allowed to see at training time.
    failure_stdin: str | None = None
    failure_expected: str | None = None
    failure_actual: str | None = None
    failure_traceback: str | None = None
    total_wall_seconds: float = 0.0
    #: Slowest single test. The *max*, not the mean: a suite of 11 fast tests
    #: and one 9-second test averages to well under the cap while sitting right
    #: on it, and it is the max that decides whether the verdict is stable.
    max_test_wall_seconds: float = 0.0
    per_test: list[Outcome] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.outcome is Outcome.PASS and self.n_passed == self.n_tests


def evaluate_program(
    code: str,
    tests: Sequence[TestCase],
    *,
    limits: Limits | None = None,
    run_root: str | os.PathLike[str] | None = None,
    stop_after_failures: int = 1,
    judge: JudgeKind = JudgeKind.EXACT,
) -> EvalReport:
    """Run `code` against `tests`, stopping after `stop_after_failures` failures.

    A `HARNESS_ERROR` on any test aborts immediately and propagates: an
    infrastructure failure must never be recorded as a policy failure.
    """
    limits = limits or Limits()
    if not tests:
        return EvalReport(
            outcome=Outcome.HARNESS_ERROR, n_tests=0, n_passed=0
        )

    n_passed = 0
    failures = 0
    report = EvalReport(outcome=Outcome.PASS, n_tests=len(tests), n_passed=0)

    for index, test in enumerate(tests):
        result = run_program(
            code, stdin=test.stdin, limits=limits, run_root=run_root
        )
        report.total_wall_seconds += result.wall_seconds
        report.max_test_wall_seconds = max(
            report.max_test_wall_seconds, result.wall_seconds
        )

        if result.outcome is Outcome.HARNESS_ERROR:
            report.outcome = Outcome.HARNESS_ERROR
            report.per_test.append(Outcome.HARNESS_ERROR)
            report.failure_traceback = result.harness_detail
            report.first_failure = index
            report.n_passed = n_passed
            return report

        if result.outcome is Outcome.PASS:
            if outputs_match(test.expected_stdout, result.stdout, judge):
                n_passed += 1
                report.per_test.append(Outcome.PASS)
                continue
            test_outcome = Outcome.WRONG_ANSWER
        else:
            test_outcome = result.outcome

        report.per_test.append(test_outcome)
        failures += 1
        if report.first_failure is None:
            report.first_failure = index
            report.outcome = test_outcome
            report.failure_stdin = test.stdin
            report.failure_expected = test.expected_stdout
            report.failure_actual = result.stdout
            report.failure_traceback = result.traceback_tail or None
        elif OUTCOME_SEVERITY[test_outcome] < OUTCOME_SEVERITY[report.outcome]:
            # Report the *worst* category seen, so a syntax error is never
            # masked by a later wrong answer.
            report.outcome = test_outcome
        if failures >= stop_after_failures:
            break

    report.n_passed = n_passed
    if n_passed == len(tests):
        report.outcome = Outcome.PASS
    return report


__all__ = [
    "EvalReport",
    "NETWORK_FILESYSTEMS",
    "SharedFilesystemSandbox",
    "assert_node_local",
    "filesystem_type",
    "is_node_local",
    "FLOAT_ABS_TOL",
    "FLOAT_REL_TOL",
    "JudgeKind",
    "Limits",
    "OUTCOME_SEVERITY",
    "Outcome",
    "RunResult",
    "TestCase",
    "evaluate_program",
    "node_local_root",
    "normalize_output",
    "outputs_match",
    "run_program",
]
