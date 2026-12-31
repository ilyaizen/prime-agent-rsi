#!/usr/bin/env python3
"""Opt-in, bounded review/revise loop for an RSI harness state (stdlib only)."""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from string import Template

import harness_state

HERE = Path(__file__).resolve().parent
DEFAULT_STATE_DIR = HERE / "gens"
HERMES_PRIME = Path.home() / ".local/bin/hermes-prime"
GOLDFISH = ("openrouter", "nvidia/nemotron-3-ultra-550b-a55b:free")
ELEPHANT = ("nous", "deepseek/deepseek-v4.1-flash-1214")
NVIDIA = ("nvidia", "nvidia/nemotron-3.5-super-vl-120b-a12b")
MODEL_ROUTES = {"goldfish": GOLDFISH, "elephant": ELEPHANT, "deep": NVIDIA}
DEFAULT_MAX_ROUNDS = 3
DEFAULT_MAX_RETRIES = 2
DEFAULT_ATTEMPT_TIMEOUT = 600
MAX_ROUNDS = 10
MAX_RETRIES = 4
MAX_TIMEOUT = 1800
MAX_OUTPUT = 1024 * 1024
MAX_SESSION_BYTES = 32 * MAX_OUTPUT
CLEANUP_TIMEOUT = 2
ROUTE_LEDGER_SCRIPT = Path("plugins/advanced-delegation/skills/model-routing/scripts/route_ledger.py")

REVIEWER_BRIEF_TEMPLATE = Template("""You are a strict reviewer for Prime Agent RSI harness state evolution.
Review the candidate against the brief. Do not call tools. Reply with exactly one JSON object:
{"verdict": "approve", "findings": []}
OR {"verdict": "reject", "findings": ["specific actionable issue"]}
Approve only if the candidate meets the brief with no issues. Reject with nonempty findings
otherwise. Check schema, entry and word limits, required fields, and semantic correctness.
No extra fields, prose, Markdown, or reasoning.

Brief:
$brief

Candidate harness_state.json:
$state_json""")

REVISER_BRIEF_TEMPLATE = Template("""You are a reviser for Prime Agent RSI harness state evolution.
Address all previous reviewer findings. Do not call tools or edit files. Reply with ONLY the
complete corrected harness_state.json (schema 1), no prose, Markdown, or reasoning.

Findings (JSON):
$findings

Original brief:
$brief

Rejected candidate harness_state.json:
$state_json""")


def strict_json(text: str):
    """One JSON value, no duplicate keys or non-finite numbers anywhere."""
    def pairs(items):
        obj = {}
        for key, value in items:
            if key in obj:
                raise ValueError("duplicate JSON key")
            obj[key] = value
        return obj

    def invalid(_):
        raise ValueError("non-finite JSON number")

    def floating(s):
        value = float(s)
        return value if math.isfinite(value) else invalid(s)

    return json.loads(text, object_pairs_hook=pairs, parse_constant=invalid, parse_float=floating)


def parse_state(text: str) -> dict:
    state = strict_json(text)
    if not harness_state.validate_state(state)[0] or type(state["schema"]) is not int:
        raise ValueError("invalid harness state schema")
    return state


def build_reviewer_brief(brief: str, state: str) -> str:
    return REVIEWER_BRIEF_TEMPLATE.substitute(brief=brief, state_json=state)


def build_reviser_brief(brief: str, state: str, findings: list[str]) -> str:
    return REVISER_BRIEF_TEMPLATE.substitute(brief=brief, state_json=state, findings=json.dumps(findings))


def parse_reviewer_output(text: str) -> tuple[str, list[str]]:
    data = strict_json(text)
    if not isinstance(data, dict) or data.keys() != {"verdict", "findings"}:
        raise ValueError("invalid verdict fields")
    verdict, findings = data["verdict"], data["findings"]
    if (verdict not in ("approve", "reject") or not isinstance(findings, list)
            or not all(isinstance(f, str) and f.strip() for f in findings)
            or bool(findings) != (verdict == "reject")):
        raise ValueError("invalid verdict or findings")
    return verdict, findings


def validate_limits(rounds: int, retries: int, timeout: int):
    if not 1 <= rounds <= MAX_ROUNDS:
        raise ValueError(f"rounds must be 1..{MAX_ROUNDS}")
    if not 0 <= retries <= MAX_RETRIES:
        raise ValueError(f"max retries must be 0..{MAX_RETRIES}")
    if not 1 <= timeout <= MAX_TIMEOUT:
        raise ValueError(f"attempt timeout must be 1..{MAX_TIMEOUT} seconds")


@dataclass
class Usage:
    tokens_input: int = 0
    tokens_output: int = 0
    tokens_cache_read: int = 0
    tokens_cache_write: int = 0
    responses: int = 0
    known_cost_usd: float = 0.0
    cost_usd: float | None = None
    usage_complete: bool = False

    @property
    def tokens_total(self):
        return self.tokens_input + self.tokens_output + self.tokens_cache_read + self.tokens_cache_write


def reported_cost(value):
    if type(value) not in (float, int):
        return None
    try:
        return float(value) if math.isfinite(value) and value >= 0 else None
    except OverflowError:
        return None


def session_usage(run_dir: Path) -> Usage:
    """Count complete assistant usage, not duplicated watch/event totals."""
    usage = Usage()
    by_id: dict[str, tuple[tuple[int, ...], float | None]] = {}
    keys = ("input", "output", "cacheRead", "cacheWrite")
    complete = True
    remaining = MAX_SESSION_BYTES
    sessions = run_dir / "sessions"
    if sessions.is_symlink():
        return usage
    for path in sorted(sessions.glob("*.jsonl")):
        try:
            if not path.is_file() or path.is_symlink():
                complete = False
                continue
            with path.open("rb") as stream:
                while line := stream.readline(min(remaining, MAX_OUTPUT) + 1):
                    remaining -= len(line)
                    if remaining < 0 or len(line) > MAX_OUTPUT:
                        complete = False
                        break
                    try:
                        row = strict_json(line.decode("utf-8"))
                    except (ValueError, RecursionError):
                        complete = False
                        continue
                    msg = row.get("message") if isinstance(row, dict) and row.get("type") == "message" else None
                    if not isinstance(msg, dict) or msg.get("role") != "assistant":
                        continue
                    data, rid = msg.get("usage"), msg.get("responseId")
                    if not isinstance(rid, str) or not rid or not isinstance(data, dict):
                        complete = False
                        continue
                    counts = tuple(data.get(k, 0 if k in keys[2:] else None) for k in keys)
                    if any(type(n) is not int or not 0 <= n < 10**12 for n in counts):
                        complete = False
                        continue
                    cost = data.get("cost")
                    cost = reported_cost(cost.get("total") if isinstance(cost, dict) else cost)
                    if rid in by_id:
                        old_counts, old_cost = by_id[rid]
                        if old_counts != counts or (old_cost is not None and cost not in (None, old_cost)):
                            complete = False
                        if old_cost is not None or old_counts != counts:
                            continue
                    by_id[rid] = counts, cost
        except OSError:
            complete = False
        if remaining <= 0:
            break
    usage.responses = len(by_id)
    usage.usage_complete = bool(by_id) and complete
    for (inp, out, read, write), cost in by_id.values():
        usage.tokens_input += inp
        usage.tokens_output += out
        usage.tokens_cache_read += read
        usage.tokens_cache_write += write
        if cost is not None:
            usage.known_cost_usd += cost
    if usage.usage_complete and all(cost is not None for _, cost in by_id.values()):
        usage.cost_usd = usage.known_cost_usd
    return usage


@dataclass
class Attempt:
    role: str
    provider: str
    model: str
    round: int
    attempt: int
    fallback: bool
    usage: Usage
    duration_sec: float = 0.0
    launcher_pid: int | None = None
    watch_pid: int | None = None
    exit_code: int | None = None
    verdict: str = "error"
    error: str = ""

    def row(self):
        row = asdict(self)
        row.update(row.pop("usage"))
        row["tokens_cache"] = self.usage.tokens_cache_read + self.usage.tokens_cache_write
        row["tokens_total"] = self.usage.tokens_total
        row["output_tokens_per_sec"] = self.usage.tokens_output / self.duration_sec if self.duration_sec else 0.0
        return row


@dataclass
class ReviewResult:
    approved: bool
    approved_path: str | None
    rounds_completed: int
    attempts: list[Attempt]
    error: str = ""
    status: str = "review-error"

    def summary(self):
        attempts = [a.row() for a in self.attempts]
        known = sum(a.usage.known_cost_usd for a in self.attempts)
        complete = all(a.usage.cost_usd is not None for a in self.attempts)
        return dict(approved=self.approved, approved_path=self.approved_path,
                    rounds_completed=self.rounds_completed, attempts=attempts,
                    total_tokens=sum(a.usage.tokens_total for a in self.attempts),
                    total_cost_usd=known if complete else None, known_cost_usd=known,
                    error=self.error, status=self.status)


def hermes_home() -> Path:
    return Path(os.environ.get("HERMES_HOME") or Path.home() / (".hermes" + os.environ.get("HERMES_DATA_DIR_SUFFIX", ""))).expanduser().resolve()


def sandbox_command(launcher: Path, temp: Path, work: str, provider: str, model: str,
                    timeout: int, *, offline: bool) -> list[str]:
    """Run the unchanged installed launcher as PID 1 in a disposable namespace.

    The launcher starts prime-agent in a separate session and blocks draining
    stdout before waiting. Killing the PID namespace also kills that worker,
    its kernel, and any separate daemon groups, even when stdout stays open.
    """
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise OSError("bwrap unavailable")
    argv = [bwrap, "--unshare-user", "--unshare-pid", "--as-pid-1", "--die-with-parent",
            "--unshare-ipc", "--cap-drop", "ALL",
            "--ro-bind", "/usr", "/usr", "--ro-bind", "/etc", "/etc",
            "--ro-bind-try", "/run/systemd/resolve", "/run/systemd/resolve",
            "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
            "--bind", str(temp), "/work", "--chdir", f"/work/{work}",
            "--setenv", "HOME", "/work/home", "--setenv", "HERMES_HOME", "/work/home/.hermes",
            "--setenv", "TMPDIR", "/tmp", "--setenv", "PATH", "/usr/bin:/bin",
            "--setenv", "LANG", "C.UTF-8", "--setenv", "PRIME_NO_WINDOW", "1",
            "--ro-bind", str(launcher), "/launcher"]
    for name in ("bin", "sbin", "lib", "lib64"):
        system = Path("/") / name
        if system.is_symlink():
            argv += ["--symlink", os.readlink(system), str(system)]
        elif system.is_dir():
            argv += ["--ro-bind", str(system), str(system)]
    if offline:
        argv += ["--unshare-net"]
    else:
        home = Path.home()
        agent = home / ".prime/agent"
        argv += ["--ro-bind", str(home / ".local/bin/prime-agent"), "/work/home/.local/bin/prime-agent",
                 "--ro-bind", str(home / ".local/share/prime-agent"), "/work/home/.local/share/prime-agent"]
        for name in ("kernel-venv", "kernel-python"):
            path = agent / name
            if path.is_dir():
                # venv symlinks can target absolute paths in the managed Python tree.
                argv += ["--ro-bind", str(path), str(path), "--ro-bind", str(path), f"/work/home/.prime/agent/{name}"]
        if provider == "openrouter" and (agent / "auth.json").is_file():
            argv += ["--ro-bind", str(agent / "auth.json"), "/work/home/.prime/agent/auth.json"]
        if provider != "openrouter":
            argv += ["--ro-bind", str(hermes_home() / "proxy_token"), "/work/home/.hermes/proxy_token"]
    return argv + ["--", "/launcher", f"/work/{work}", "/work/brief.txt",
                   "--provider", provider, "--model", model, "--timeout", str(timeout)]


def launcher_env(provider: str, offline: bool) -> dict[str, str]:
    # Pass credentials by environment, not via bwrap's argv. Don't inherit
    # cwd, daemon sockets, PYTHONPATH, or unrelated environment secrets.
    key = {"openrouter": "OPENROUTER_API_KEY", "nvidia": "NVIDIA_API_KEY"}.get(provider)
    if offline or not key or not os.environ.get(key):
        return {}
    return {key: os.environ[key]}


def matching_run(runs: Path, work: str, model: str, start: float, end: float) -> tuple[Path, dict] | None:
    matches = []
    for path in runs.glob("*"):
        watch = path / "watch.json"
        try:
            if path.is_symlink() or watch.is_symlink() or not watch.is_file() or watch.stat().st_size > 8192:
                continue
            info = strict_json(watch.read_text(encoding="utf-8"))
            if (isinstance(info, dict) and type(info.get("pid")) is int and info["pid"] == 1
                    and info.get("repo") == work and info.get("model") == model
                    and type(info.get("start")) in (float, int) and start <= info["start"] <= end
                    and watch.stat().st_mtime_ns >= int(start * 1e9)):
                matches.append((path, info))
        except (OSError, ValueError, RecursionError):
            continue
    return matches[0] if len(matches) == 1 else None


def read_deltas(path: Path) -> str | None:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_OUTPUT:
        raise ValueError("missing or oversized delta file")
    chunks = []
    with path.open(encoding="utf-8", newline="") as stream:
        for line in stream:
            row = strict_json(line)
            if (not isinstance(row, dict) or row.keys() != {"type", "delta"}
                    or row["type"] != "text_delta" or not isinstance(row["delta"], str)):
                raise ValueError("invalid text delta")
            chunks.append(row["delta"])
    return "".join(chunks) if chunks else None


class WatchMirror:
    """Publish a sandboxed hermes-prime attempt into the live prime-watch runs dir.

    The launcher writes watch.json and its whitelisted public text_deltas under
    the sandbox HOME, which is deleted with the attempt. Mirroring those files
    under ~/.local/state/hermes-prime/runs lets prime-watch stream the review
    and revision messages (openrouter/nous/nvidia routes) while they run.
    """

    def __init__(self, model: str, started: float, pid: int):
        self.model = model
        self.started = started
        self.pid = pid
        self.root = Path.home() / ".local/state/hermes-prime/runs"
        self.dir: Path | None = None
        self.src: Path | None = None
        self.offset = 0

    def _write(self, info: dict) -> None:
        tmp = self.dir / "watch.tmp"
        tmp.write_text(json.dumps(info))
        tmp.replace(self.dir / "watch.json")

    def _locate(self, runs: Path) -> bool:
        if self.dir is not None:
            return True
        try:
            found = sorted(runs.glob("*/watch.json"))
        except OSError:
            return False
        if not found:
            return False
        self.src = found[-1].parent
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(self.started))
        mirror = self.root / f"{stamp}-{self.pid}-review"
        try:
            (mirror / "sessions").mkdir(parents=True, exist_ok=True)
            (mirror / "text_deltas.jsonl").touch()
            self.dir = mirror
            self._write({"model": self.model, "repo": "prime-agent-rsi-review",
                         "start": self.started, "pid": self.pid, "exit": None})
        except OSError:
            self.dir = None
            return False
        return True

    def poll(self, runs: Path) -> None:
        if not self._locate(runs):
            return
        try:
            data = (self.src / "text_deltas.jsonl").read_bytes()
        except OSError:
            return
        cut = data.rfind(b"\n") + 1 if data else 0
        if cut > self.offset:
            try:
                with (self.dir / "text_deltas.jsonl").open("ab") as out:
                    out.write(data[self.offset:cut])
            except OSError:
                return
            self.offset = cut
        self._copy_sessions()

    def _copy_sessions(self) -> None:
        try:
            files = sorted((self.src / "sessions").glob("*.jsonl"))
        except OSError:
            return
        for path in files:
            try:
                data = path.read_bytes()
                dest = self.dir / "sessions" / path.name
                if dest.is_file() and dest.read_bytes() == data:
                    continue
                tmp = dest.with_name(dest.name + ".tmp")
                tmp.write_bytes(data)
                tmp.replace(dest)
            except OSError:
                continue

    def finish(self, runs: Path, exit_code, finished: float) -> None:
        if not self._locate(runs):
            return
        self.poll(runs)
        try:
            self._write({"model": self.model, "repo": "prime-agent-rsi-review",
                         "start": self.started, "pid": self.pid,
                         "exit": exit_code, "end": finished})
        except OSError:
            pass


def run_attempt(metrics: Attempt, brief: str, state: bytes, timeout: int, launcher: Path,
                *, offline: bool, secret: str) -> str | None:
    start = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix="prime-review-") as directory:
            temp = Path(directory)
            work = temp.name
            (temp / work / "current").mkdir(parents=True)
            (temp / work / "current/harness_state.json").write_bytes(state)
            (temp / "brief.txt").write_bytes(brief.encode("utf-8"))
            agent = temp / "home/.prime/agent"
            agent.mkdir(parents=True)
            (agent / "settings.json").write_text(json.dumps({"onboardingCompleted": True,
                "onboardingShown": True, "autoRefine": {"enabled": False}}), encoding="utf-8")
            argv = sandbox_command(launcher, temp, work, metrics.provider, metrics.model, timeout, offline=offline)
            with tempfile.TemporaryFile(dir=temp) as output:
                started = time.time()
                runs = temp / "home/.local/state/hermes-prime/runs"
                proc = subprocess.Popen(argv, cwd=temp / work, env=launcher_env(metrics.provider, offline),
                                        stdin=subprocess.DEVNULL, stdout=output, stderr=None if offline else subprocess.DEVNULL,
                                        start_new_session=True)
                metrics.launcher_pid = proc.pid
                mirror = None if offline else WatchMirror(metrics.model, started, proc.pid)
                try:
                    deadline = start + timeout
                    while True:
                        code = proc.poll()
                        if code is not None:
                            metrics.exit_code = code
                            break
                        if time.monotonic() >= deadline:
                            metrics.exit_code = 124
                            break
                        if mirror is not None:
                            try:
                                mirror.poll(runs)
                            except OSError:
                                pass
                        time.sleep(0.2)
                finally:
                    if proc.returncode is None:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        proc.wait(timeout=CLEANUP_TIMEOUT)
                    finished = time.time()
                    metrics.duration_sec = time.monotonic() - start
                    if mirror is not None:
                        try:
                            mirror.finish(runs, metrics.exit_code, finished)
                        except OSError:
                            pass
                # Don't follow a sandbox-created parent symlink when reading from the host.
                match = (matching_run(runs, work, metrics.model, started, finished)
                         if runs.resolve() == temp.resolve() / "home/.local/state/hermes-prime/runs" else None)
                if match:
                    run, info = match
                    metrics.watch_pid = info["pid"]
                    metrics.usage = session_usage(run)
                if metrics.exit_code != 0:
                    metrics.verdict = "timeout" if metrics.exit_code == 124 else "error"
                    metrics.error = "attempt-timeout" if metrics.exit_code == 124 else "nonzero-exit"
                    return None
                if not match or type(info.get("exit")) is not int or info["exit"] != 0 or not (
                        type(info.get("end")) in (float, int) and info["start"] <= info["end"] <= finished):
                    metrics.error = "missing-or-mismatched-run"
                    return None
                output.seek(0)
                raw = output.read(MAX_OUTPUT + 1)
                if len(raw) > MAX_OUTPUT:
                    raise ValueError("oversized answer")
                text = raw.decode("utf-8")
                deltas = read_deltas(run / "text_deltas.jsonl")
                # The launcher appends one newline; don't normalize the answer itself.
                if not text.endswith("\n"):
                    raise ValueError("incomplete launcher answer")
                text = text[:-1]
                if deltas is not None and text != deltas:
                    raise ValueError("answer differs from run deltas")
                if secret and secret in text:
                    raise ValueError("credential in answer")
                return text
    except (ValueError, RecursionError):
        metrics.verdict, metrics.error = "invalid_output", "invalid-answer-stream"
    except (OSError, subprocess.TimeoutExpired):
        metrics.error = "launcher-or-cleanup-error"
    finally:
        if not metrics.duration_sec:
            metrics.duration_sec = time.monotonic() - start
    return None


def route_recorder():
    """Best effort: use the installed `add` API only for synced provider/model matches."""
    home = hermes_home()
    script = home / ROUTE_LEDGER_SCRIPT
    if not script.is_file():
        script = Path.home() / ".hermes" / ROUTE_LEDGER_SCRIPT
    if not script.is_file():
        return None
    try:
        config = home / "plugin-data/advanced-delegation/routes.json"
        routes = json.loads(config.read_text(encoding="utf-8"))["routes"]
        by_model = {(r["where"], r["model"]): r["name"] for r in routes}
    except (ValueError, OSError, KeyError, TypeError):
        return None

    def record(a: Attempt):
        route = by_model.get((a.provider, a.model))
        if not route:
            return "unmapped"
        success = a.verdict in {"approve", "reject", "revised"}
        args = [sys.executable, str(script), "add", "--class", "review" if a.role == "reviewer" else "data-reshape",
                "--difficulty", "3", "--route=" + route, "--outcome", "pass" if success else "fail",
                "--attempt", str(a.attempt), "--task", "RSI harness " + a.role,
                "--project", "prime-agent-rsi", "--evidence", a.verdict + (":" + a.error if a.error else "")]
        if not success:
            args += ["--cause", "model" if a.verdict == "invalid_output" else "env"]
        try:
            proc = subprocess.run(args, env={**os.environ, "HERMES_HOME": str(home)},
                                  stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL, timeout=2)
            return "recorded" if proc.returncode == 0 else "failed"
        except (OSError, subprocess.TimeoutExpired):
            return "failed"
    return record


def write_new(path: Path, data: bytes):
    """Publish a complete, new file; never follow or replace an existing path."""
    with tempfile.NamedTemporaryFile(dir=path.parent) as staged:
        staged.write(data)
        staged.flush()
        os.link(staged.name, path)


def run_review(candidate_path: Path, brief_path: Path, *, approved_output: Path, ledger_path: Path,
               max_rounds: int = DEFAULT_MAX_ROUNDS, attempt_timeout: int = DEFAULT_ATTEMPT_TIMEOUT,
               max_retries: int = DEFAULT_MAX_RETRIES, nvidia_fallback: bool = True,
               model_tier: str = "goldfish", allow_nonfree: bool = False, emit: bool = True,
               budget_usd: float | None = None, global_ledger: bool = False, secret: str = "") -> ReviewResult:
    validate_limits(max_rounds, max_retries, attempt_timeout)
    reviser = MODEL_ROUTES[model_tier]
    if reviser == ELEPHANT and not allow_nonfree:
        raise ValueError("elephant uses a paid reviser; pass --allow-nonfree")
    if os.path.lexists(approved_output):
        raise ValueError("approval output already exists")
    state = candidate_path.read_bytes()
    state_obj = parse_state(state.decode("utf-8"))
    brief = brief_path.read_text(encoding="utf-8")
    if not brief.strip():
        raise ValueError("brief is empty")
    if secret and (secret in brief or secret in json.dumps(state_obj, ensure_ascii=False)):
        raise ValueError("refusing review input containing a credential")
    fake = os.environ.get("PRIME_REVIEW_LAUNCHER")
    launcher = Path(fake).resolve() if fake else HERMES_PRIME
    if not launcher.is_file():
        raise ValueError("review launcher not installed")
    recorder = route_recorder() if global_ledger and not fake else None
    attempts: list[Attempt] = []
    spent = 0.0
    round_num = 0

    def result(status: str, error: str = "") -> ReviewResult:
        approved = status == "review-approved"
        return ReviewResult(approved, str(approved_output) if approved else None,
                            round_num, attempts, error, status)

    with ledger_path.open("x", encoding="utf-8") as ledger:
        def step(role: str, primary: tuple[str, str], prompt: str):
            nonlocal spent
            primary_attempts = max_retries + 1
            routes = [primary] * primary_attempts
            if nvidia_fallback and primary != NVIDIA:
                routes.append(NVIDIA)  # a single fallback, not a second retry loop
            for num, (provider, model) in enumerate(routes, 1):
                if budget_usd is not None and spent >= budget_usd:
                    return "budget-cap", None
                a = Attempt(role, provider, model, round_num, num, (provider, model) != primary, Usage())
                answer = run_attempt(a, prompt, state, attempt_timeout, launcher, offline=bool(fake), secret=secret)
                payload = None
                if answer is not None:
                    try:
                        if role == "reviewer":
                            verdict, findings = parse_reviewer_output(answer)
                            if secret and any(secret in finding for finding in findings):
                                raise ValueError("credential in findings")
                            a.verdict, payload = verdict, findings
                        else:
                            obj = parse_state(answer)
                            if secret and secret in json.dumps(obj, ensure_ascii=False):
                                raise ValueError("credential in revision")
                            a.verdict, payload = "revised", answer.encode("utf-8")
                    except (ValueError, RecursionError):
                        a.verdict, a.error = "invalid_output", "invalid-verdict-or-state"
                attempts.append(a)
                spent += a.usage.known_cost_usd
                row = a.row()
                ledger.write(json.dumps(row) + "\n")
                ledger.flush()
                if emit:
                    print(json.dumps(row), flush=True)
                if recorder and recorder(a) == "failed":
                    print("warning: route ledger append failed; local attempt recorded", file=sys.stderr)
                if payload is not None:
                    return a.verdict, payload
                # An invalid answer can be retried on the same route but is not an infra fallback trigger.
                if a.verdict == "invalid_output" and num >= primary_attempts:
                    break
            return "review-error", None

        for round_num in range(1, max_rounds + 1):
            verdict, findings = step("reviewer", GOLDFISH, build_reviewer_brief(brief, state.decode("utf-8")))
            if verdict == "approve":
                write_new(approved_output, state)
                return result("review-approved")
            if verdict != "reject":
                return result(verdict, "reviewer did not produce a usable verdict" if verdict != "budget-cap" else "review budget reached")
            if round_num == max_rounds:
                return result("rejected-review", "final review rejected the candidate")
            verdict, revision = step("reviser", reviser, build_reviser_brief(brief, state.decode("utf-8"), findings))
            if verdict != "revised":
                return result(verdict, "reviser did not produce a usable state" if verdict != "budget-cap" else "review budget reached")
            state = revision


def find_latest_candidate() -> Path | None:
    indexed = [(int(p.parent.name[4:]), p) for p in DEFAULT_STATE_DIR.glob("gen-*/harness_state.json")
               if p.parent.name[4:].isdecimal()]
    return max(indexed)[1] if indexed else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidate", default="auto", help="state path, or auto for highest gen-N")
    ap.add_argument("--brief", type=Path, required=True)
    ap.add_argument("--rounds", type=int, default=DEFAULT_MAX_ROUNDS)
    ap.add_argument("--attempt-timeout", type=int, default=DEFAULT_ATTEMPT_TIMEOUT)
    ap.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    ap.add_argument("--no-nvidia-fallback", action="store_true")
    ap.add_argument("--model", choices=MODEL_ROUTES, default="goldfish")
    ap.add_argument("--allow-nonfree", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--approved-output", type=Path, help="new output file; default: approved/review-*/harness_state.json")
    ap.add_argument("--ledger", type=Path, help="new attempts JSONL; default: beside approval")
    ap.add_argument("--output-metrics", type=Path, help="optional new summary JSON file")
    args = ap.parse_args(argv)
    candidate = find_latest_candidate() if args.candidate == "auto" else Path(args.candidate)
    if candidate is None:
        ap.error("no candidate in gens/gen-*/harness_state.json")
    try:
        validate_limits(args.rounds, args.max_retries, args.attempt_timeout)
        if args.model == "elephant" and not args.allow_nonfree:
            ap.error("elephant uses a paid reviser; pass --allow-nonfree")
        output = args.approved_output
        if output is None:
            directory = HERE / "approved"
            directory.mkdir(exist_ok=True)
            output = Path(tempfile.mkdtemp(prefix="review-", dir=directory)) / "harness_state.json"
        ledger = args.ledger or output.with_name(output.name + ".attempts.jsonl")
        paths = [output, ledger] + ([args.output_metrics] if args.output_metrics else [])
        if len({p.resolve() for p in paths}) != len(paths) or any(os.path.lexists(p) for p in paths):
            ap.error("approval, ledger, and metrics must be distinct new paths")
        result = run_review(candidate, args.brief, approved_output=output, ledger_path=ledger,
                            max_rounds=args.rounds, attempt_timeout=args.attempt_timeout,
                            max_retries=args.max_retries, nvidia_fallback=not args.no_nvidia_fallback,
                            model_tier=args.model, allow_nonfree=args.allow_nonfree)
        if args.output_metrics:
            write_new(args.output_metrics, (json.dumps(result.summary(), indent=1) + "\n").encode("utf-8"))
        if result.approved:
            print(f"Approved candidate: {result.approved_path}", file=sys.stderr)
        else:
            print(result.error, file=sys.stderr)
        if args.verbose:
            print(f"Attempts: {len(result.attempts)}; ledger: {ledger}", file=sys.stderr)
        return 0 if result.approved else 1 if result.status == "rejected-review" else 2
    except (OSError, ValueError, RecursionError):
        print("review setup or output failed (check input and destination files)", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("review interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
