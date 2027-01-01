#!/usr/bin/env python3
"""Evaluate a Prime Agent continual-harness generation on a task split.

Each (task, repeat) gets a fresh sandbox directory with a private agent dir
(``home/.prime/agent``) holding models.json, settings.json, auth.json and the
candidate ``harness/harness_state.json``. Inside bwrap the task directory is
``/work/task`` and the agent dir is ``/work/home/.prime/agent``; the host home
is hidden except read-only Prime Agent install and kernel-venv binds.

Prime Agent 0.10.10 has no temperature control (probe Q3), so by default the
models.json baseUrl points at a local streaming proxy that injects
``"temperature": 0`` into /v1/chat/completions requests and forwards everything
else unchanged. ``--no-temp-proxy`` points models.json straight at the provider.

Token usage is read from the session JSONL files Prime Agent writes under
``<agent_dir>/sessions/*.jsonl``: assistant message rows and ``model_usage``
custom rows. Cost is computed at Nous list prices from <base>/models, never
from Prime Agent's own fallback cost.

The Nous token is read at runtime from ~/.hermes/auth.json
(providers.nous.access_token). It is never written to disk or printed, and this
module NEVER calls the OAuth refresh endpoint.

Standard library only.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import http.client
import json
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import harness_state
import tasks

HERE = Path(__file__).resolve().parent
MODEL = "deepseek/deepseek-v4.1-flash-1214"
PROVIDER = "nous"
API_KEY_ENV = "NOUS_API_KEY"
MODEL_DISPLAY_NAME = "DeepSeek V4.1 Flash"
USER_AGENT = "prime-agent/0.10.10"
DEFAULT_BASE_URL = "https://inference-api.nousresearch.com/v1"
AUTH_PATH = Path.home() / ".hermes" / "auth.json"
AGENT_DIR_DEFAULT = Path.home() / ".prime" / "agent"
PRIME_BIN = Path.home() / ".local" / "bin" / "prime-agent"
PRIME_SHARE = Path.home() / ".local" / "share" / "prime-agent"
KERNEL_VENV = Path.home() / ".prime" / "agent" / "kernel-venv"
KERNEL_PYTHON = Path.home() / ".prime" / "agent" / "kernel-python"
CACHE_DIR = Path.home() / ".cache" / "prime-agent-rsi"
CACHE_TTL_S = 86400
DEFAULT_TIMEOUT_S = 600
USR_MERGE_LINKS = ("/bin", "/lib", "/lib64", "/sbin")
BWRAP = shutil.which("bwrap") or ("/usr/sbin/bwrap" if os.path.exists("/usr/sbin/bwrap") else None)

# Freehand-style variant: short system prompt, no skills except compact.
SLIM_PROMPT = ("You are a coding agent. Your one tool is a persistent Python REPL; use it for files "
               "and shell commands. Do the task in the working directory, then reply briefly.")
SLIM_ARGS = ["--system-prompt", SLIM_PROMPT, "--no-skills",
             "--skill", str(PRIME_SHARE / "skills" / "compact")]


# --------------------------------------------------------------------------
# auth, pricing, cost

def _parse_iso(value) -> dt.datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed


def read_nous_auth() -> dict:
    """Read the Nous provider credentials without ever refreshing them.

    Returns {'base_url', 'access_token', 'expires_at'}. Raises RuntimeError when
    the token is expired or missing; the evaluator never calls the OAuth
    refresh endpoint and never includes the token in an error message.
    """
    try:
        data = json.loads(AUTH_PATH.read_text(encoding="utf-8"))
        n = data["providers"]["nous"]
    except Exception as e:
        raise RuntimeError(f"cannot read Nous provider auth from {AUTH_PATH}: {type(e).__name__}") from None
    token = n.get("access_token")
    if not isinstance(token, str) or not token:
        raise RuntimeError(f"no access_token in {AUTH_PATH} providers.nous")
    base_url = str(n.get("inference_base_url") or DEFAULT_BASE_URL).rstrip("/")
    expires_at = n.get("expires_at")
    exp_dt = _parse_iso(expires_at)
    if exp_dt is not None:
        now = dt.datetime.now(dt.timezone.utc)
        if now > exp_dt:
            raise RuntimeError(
                f"Nous access token expired at {expires_at} (now {now.isoformat(timespec='seconds')}). "
                "Refresh Hermes auth first; this evaluator never calls the OAuth refresh endpoint."
            )
    return {"base_url": base_url, "access_token": token, "expires_at": expires_at}


def _http_json(url: str, headers: dict, timeout: float = 30, attempts: int = 2) -> dict:
    last: Exception | None = None
    for i in range(attempts):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            last = e
            if i < attempts - 1:
                time.sleep(1.5)
    raise last or RuntimeError("request failed")


def pricing(base_url: str, token: str, model: str = MODEL) -> dict | None:
    """Per-token USD prices for `model` from <base>/models, cached for a day.

    Returns {'prompt', 'completion', 'cache_read'} or None when unknown.
    """
    cache = None
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tag = hashlib.sha1(base_url.encode("utf-8")).hexdigest()[:10]
        cache = CACHE_DIR / f"models-{tag}.json"
        if cache.exists() and time.time() - cache.stat().st_mtime < CACHE_TTL_S:
            models = json.loads(cache.read_text(encoding="utf-8"))
        else:
            data = _http_json(
                base_url.rstrip("/") + "/models",
                {"Authorization": f"Bearer {token}", "User-Agent": USER_AGENT},
                timeout=30, attempts=2,
            )
            models = data.get("data", []) if isinstance(data, dict) else []
            cache.write_text(json.dumps(models), encoding="utf-8")
    except Exception:
        if cache is None:
            return None
        try:
            models = json.loads(cache.read_text(encoding="utf-8"))
        except Exception:
            return None
    if not isinstance(models, list):
        return None
    for m in models:
        if isinstance(m, dict) and m.get("id") == model:
            p = m.get("pricing") or {}
            try:
                prompt = float(p.get("prompt", 0) or 0)
                completion = float(p.get("completion", 0) or 0)
                cache_read = float(p.get("input_cache_read", prompt) or 0)
            except (TypeError, ValueError):
                return None
            return {"prompt": prompt, "completion": completion, "cache_read": cache_read}
    return None


def cost_usd(usage: dict, prices: dict | None) -> float | None:
    """Nous list-price cost from Prime Agent usage buckets.

    Prime Agent usage: prompt total = input + cacheRead + cacheWrite, where
    `input` is the non-cached prompt, `cacheRead` the cached prompt and
    `cacheWrite` prompt tokens written to cache (billed at prompt price).
    """
    if not prices:
        return None
    try:
        inp = float(usage.get("input", 0) or 0)
        out = float(usage.get("output", 0) or 0)
        cached = float(usage.get("cacheRead", 0) or 0)
        written = float(usage.get("cacheWrite", 0) or 0)
        p_prompt = float(prices.get("prompt", 0) or 0)
        p_completion = float(prices.get("completion", 0) or 0)
        p_cached = prices.get("cache_read")
        p_cached = p_prompt if p_cached is None else float(p_cached or 0)
    except (TypeError, ValueError):
        return None
    return inp * p_prompt + cached * p_cached + written * p_prompt + out * p_completion


# --------------------------------------------------------------------------
# temperature proxy

class TempProxy:
    """Loopback HTTP proxy that injects temperature=0 into chat completions.

    Accepts POST from Prime Agent (models.json baseUrl http://127.0.0.1:<port>/v1),
    parses the JSON body, sets "temperature": 0 when the key is absent, and
    forwards to the real provider base URL over http.client, streaming the
    response back as chunked bytes with Connection: close. The client's
    Authorization header and other end-to-end headers are forwarded unchanged;
    Accept-Encoding is forced to identity. No tokens, headers or bodies are
    logged or persisted; only counters live in self.stats.
    """

    def __init__(self, upstream_base: str):
        self.upstream_base = upstream_base.rstrip("/")
        u = urllib.parse.urlsplit(self.upstream_base)
        if u.scheme not in ("http", "https") or not u.hostname:
            raise ValueError("TempProxy needs an http(s) upstream base URL")
        self._scheme = u.scheme
        self._host = u.hostname
        self._port = u.port or (443 if u.scheme == "https" else 80)
        self._base_path = u.path.rstrip("/")
        self.stats = {"requests": 0, "injected": 0, "had_temperature": 0, "upstream_errors": 0}
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    # ---- lifecycle ----

    def start(self) -> "TempProxy":
        server = _ProxyHTTPServer(("127.0.0.1", 0), _ProxyHandler)
        server.proxy = self
        self._server = server
        self._thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        self._thread.start()
        return self

    @property
    def port(self) -> int:
        assert self._server is not None
        return int(self._server.server_address[1])

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def stop(self) -> None:
        srv, self._server = self._server, None
        if srv is not None:
            try:
                srv.shutdown()
            except Exception:
                pass
            try:
                srv.server_close()
            except Exception:
                pass

    def __enter__(self) -> "TempProxy":
        return self.start()

    def __exit__(self, *exc) -> bool:
        self.stop()
        return False

    # ---- request handling ----

    def _bump(self, key: str, n: int = 1) -> None:
        with self._lock:
            self.stats[key] = self.stats.get(key, 0) + n

    def _handle_post(self, handler: "BaseHTTPRequestHandler") -> None:
        self._bump("requests")
        try:
            length = int(handler.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        body = handler.rfile.read(length) if length > 0 else b""
        try:
            obj = json.loads(body.decode("utf-8"))
        except Exception:
            obj = None
        if isinstance(obj, dict):
            if "temperature" in obj:
                self._bump("had_temperature")
            else:
                obj["temperature"] = 0
                body = json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
                self._bump("injected")

        fwd_headers: dict[str, str] = {}
        for k, v in handler.headers.items():
            lk = k.lower()
            if lk in ("host", "content-length", "accept-encoding", "connection",
                      "transfer-encoding", "proxy-connection"):
                continue
            fwd_headers[k] = v
        fwd_headers["Accept-Encoding"] = "identity"
        fwd_headers["Content-Length"] = str(len(body))

        path = handler.path or "/"
        if self._base_path and not (path == self._base_path or path.startswith(self._base_path + "/")):
            up_path = self._base_path + (path if path.startswith("/") else "/" + path)
        else:
            up_path = path

        conn_cls = http.client.HTTPSConnection if self._scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(self._host, self._port, timeout=600)
        started = False
        try:
            conn.request("POST", up_path, body=body, headers=fwd_headers)
            resp = conn.getresponse()
            started = True
            handler.send_response(resp.status)
            ct = resp.getheader("Content-Type") or "text/event-stream"
            handler.send_header("Content-Type", ct)
            handler.send_header("Cache-Control", "no-cache")
            handler.send_header("Connection", "close")
            handler.send_header("Transfer-Encoding", "chunked")
            handler.end_headers()
            handler.close_connection = True
            while True:
                chunk = resp.read(4096)
                if not chunk:
                    break
                handler.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                handler.wfile.flush()
            handler.wfile.write(b"0\r\n\r\n")
            handler.wfile.flush()
        except Exception:
            self._bump("upstream_errors")
            if not started:
                try:
                    payload = b'{"error":{"message":"temperature proxy upstream error","type":"proxy_error"}}'
                    handler.send_response(502)
                    handler.send_header("Content-Type", "application/json")
                    handler.send_header("Content-Length", str(len(payload)))
                    handler.send_header("Connection", "close")
                    handler.end_headers()
                    handler.wfile.write(payload)
                    handler.wfile.flush()
                except Exception:
                    pass
            handler.close_connection = True
        finally:
            try:
                conn.close()
            except Exception:
                pass


class _ProxyHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    proxy: TempProxy


class _ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):  # never log requests, headers or bodies
        return

    def do_POST(self):
        self.server.proxy._handle_post(self)

    def do_GET(self):
        payload = b'{"error":{"message":"method not allowed","type":"proxy_error"}}'
        self.send_response(405)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)
        self.close_connection = True


# --------------------------------------------------------------------------
# redaction

def redact(text: str | None, token: str) -> str:
    if not text:
        return ""
    if token:
        return text.replace(token, "[REDACTED]")
    return text


# --------------------------------------------------------------------------
# sandbox + agent config

def _usr_link_args() -> list[str]:
    """Derive /bin, /lib, /lib64, /sbin inside the sandbox from the host layout."""
    args: list[str] = []
    for link in USR_MERGE_LINKS:
        if not os.path.exists(link):
            continue
        real = os.path.realpath(link)
        if real.startswith("/usr/"):
            args += ["--symlink", real[1:], link]
        else:
            args += ["--ro-bind", real, link]
    return args


def write_agent_dir(agent_dir: str | Path, state: dict, base_url: str, model: str = MODEL) -> None:
    agent_dir = Path(agent_dir)
    agent_dir.mkdir(parents=True, exist_ok=True)
    ua = {"User-Agent": USER_AGENT}
    models_cfg = {
        "providers": {
            PROVIDER: {
                "name": "Nous Research",
                "api": "openai-completions",
                "baseUrl": base_url,
                "apiKey": API_KEY_ENV,
                "headers": dict(ua),
                "models": [{
                    "id": model,
                    "name": MODEL_DISPLAY_NAME,
                    "api": "openai-completions",
                    "baseUrl": base_url,
                    "contextWindow": 128000,
                    "maxTokens": 8192,
                    "headers": dict(ua),
                }],
            }
        }
    }
    settings_cfg = {
        "defaultProvider": PROVIDER,
        "defaultModel": model,
        "onboardingCompleted": True,
        "onboardingShown": True,
        "harnessRefinements": True,
        "telemetry": {"noticeShown": True},
        "autoRefine": {"enabled": False},
    }
    (agent_dir / "models.json").write_text(json.dumps(models_cfg, indent=1) + "\n", encoding="utf-8")
    (agent_dir / "settings.json").write_text(json.dumps(settings_cfg, indent=1) + "\n", encoding="utf-8")
    (agent_dir / "auth.json").write_text("{}\n", encoding="utf-8")
    (agent_dir / "harness").mkdir(parents=True, exist_ok=True)
    harness_state.dump_state(agent_dir / "harness" / "harness_state.json", state)


def build_bwrap_argv(task_dir: Path, home_dir: Path, prompt: str, token: str,
                     model: str = MODEL, extra_args: list[str] | None = None) -> list[str]:
    """bwrap argv mirroring the verified probe Q2 template."""
    bwrap = BWRAP or "bwrap"
    home = str(Path.home())
    argv = [
        bwrap, "--die-with-parent", "--unshare-pid",
        "--ro-bind", "/usr", "/usr",
        *_usr_link_args(),
        "--ro-bind", "/etc", "/etc",
        "--dir", "/run",
    ]
    if os.path.exists("/run/systemd/resolve"):
        argv += ["--dir", "/run/systemd", "--ro-bind", "/run/systemd/resolve", "/run/systemd/resolve"]
    argv += [
        "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
        "--dir", home,
        "--dir", f"{home}/.local",
        "--dir", f"{home}/.local/share",
        "--dir", f"{home}/.local/bin",
        "--dir", f"{home}/.prime",
        "--dir", f"{home}/.prime/agent",
        "--ro-bind", str(PRIME_SHARE), str(PRIME_SHARE),
        "--ro-bind", str(PRIME_BIN), str(PRIME_BIN),
        "--ro-bind", str(KERNEL_VENV), str(KERNEL_VENV),
        "--ro-bind", str(KERNEL_PYTHON), str(KERNEL_PYTHON),
        "--dir", "/work",
        "--bind", str(task_dir), "/work/task",
        "--bind", str(home_dir), "/work/home",
        "--chdir", "/work/task",
        "--clearenv",
        "--setenv", "PATH", "/usr/bin:/usr/sbin:/bin",
        "--setenv", "HOME", "/work/home",
        "--setenv", "LANG", "C.UTF-8",
        "--setenv", "TMPDIR", "/tmp",
        "--setenv", API_KEY_ENV, token,
        "--setenv", "PRIME_AGENT_CODING_AGENT_DIR", "/work/home/.prime/agent",
        "--setenv", "PRIME_AGENT_KERNEL_VENV", str(KERNEL_VENV),
        str(PRIME_BIN), "--cwd", "/work/task",
        "--provider", PROVIDER, "--model", model, *(extra_args or []), "-p", prompt,
    ]
    return argv


def _none_mode_cmd(task_dir: Path, agent_dir: Path, home_dir: Path, prompt: str, token: str,
                   model: str = MODEL, extra_args: list[str] | None = None) -> tuple[list[str], dict]:
    """Plain host subprocess for trusted debugging only (no isolation)."""
    argv = [str(PRIME_BIN), "--cwd", str(task_dir), "--provider", PROVIDER,
            "--model", model, *(extra_args or []), "-p", prompt]
    env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": str(home_dir),
        "LANG": "C.UTF-8",
        "TMPDIR": os.environ.get("TMPDIR", "/tmp"),
        API_KEY_ENV: token,
        "PRIME_AGENT_CODING_AGENT_DIR": str(agent_dir),
        "PRIME_AGENT_KERNEL_VENV": str(KERNEL_VENV),
    }
    return argv, env


# --------------------------------------------------------------------------
# session parsing

def _int(v) -> int:
    try:
        return int(v or 0)
    except (TypeError, ValueError):
        return 0


def _usage_tuple(u) -> tuple[int, int, int, int, int]:
    if not isinstance(u, dict):
        return 0, 0, 0, 0, 0
    inp = _int(u.get("input"))
    out = _int(u.get("output"))
    cache_read = _int(u.get("cacheRead"))
    cache_write = _int(u.get("cacheWrite"))
    tot = u.get("totalTokens")
    total = _int(tot) if tot is not None else inp + out + cache_read + cache_write
    return inp, out, cache_read, cache_write, total


def parse_sessions(agent_dir: str | Path) -> dict:
    """Sum usage across all session JSONL files in <agent_dir>/sessions.

    Counts assistant message rows (turns, stopReason, provider/model) and
    `custom` model_usage rows (plus compaction/branch_summary rows if they
    carry usage). Returns totals and the newest session file path.
    """
    agent_dir = Path(agent_dir)
    sdir = agent_dir / "sessions"
    files = sorted(sdir.glob("*.jsonl"), key=lambda p: (p.stat().st_mtime, p.name)) if sdir.is_dir() else []
    totals = {"turns": 0, "input": 0, "output": 0, "cache_read": 0, "cache_write": 0, "total": 0}
    stop_reasons: list[str] = []
    model_resolved = None
    for f in files:
        try:
            lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            if not isinstance(row, dict):
                continue
            rtype = row.get("type")
            usage = None
            is_assistant = False
            if rtype == "message":
                msg = row.get("message")
                if isinstance(msg, dict) and msg.get("role") == "assistant":
                    is_assistant = True
                    usage = msg.get("usage")
                    totals["turns"] += 1
                    sr = msg.get("stopReason")
                    if isinstance(sr, str) and sr:
                        stop_reasons.append(sr)
                    if model_resolved is None:
                        prov, mdl = msg.get("provider"), msg.get("model")
                        if isinstance(prov, str) and prov and isinstance(mdl, str) and mdl:
                            model_resolved = f"{prov}/{mdl}"
            elif rtype == "custom" and row.get("customType") == "model_usage":
                data = row.get("data")
                if isinstance(data, dict):
                    usage = data.get("usage")
            elif rtype in ("compaction", "branch_summary"):
                usage = row.get("usage")
            if usage is None:
                continue
            inp, out, cr, cw, tot = _usage_tuple(usage)
            totals["input"] += inp
            totals["output"] += out
            totals["cache_read"] += cr
            totals["cache_write"] += cw
            totals["total"] += tot
            _ = is_assistant
    return {
        "turns": totals["turns"],
        "input": totals["input"],
        "output": totals["output"],
        "cache_read": totals["cache_read"],
        "cache_write": totals["cache_write"],
        "total": totals["total"],
        "stop_reasons": stop_reasons,
        "model_resolved": model_resolved,
        "session_files": [str(f) for f in files],
        "session_jsonl": str(files[-1]) if files else None,
    }


# --------------------------------------------------------------------------
# one task

def _as_text(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    return str(v)


def run_one(task, state: dict, model: str, root: str | Path, *,
            sandbox: str = "bwrap", temp_proxy_url: str | None = None,
            base_url: str = DEFAULT_BASE_URL, timeout_s: int = DEFAULT_TIMEOUT_S,
            token: str = "", prices: dict | None = None, slim: bool = False) -> dict:
    root = Path(root)
    sb = root / task.id
    if sb.exists():
        shutil.rmtree(sb)
    task_dir = sb / "task"
    home_dir = sb / "home"
    agent_dir = home_dir / ".prime" / "agent"
    task_dir.mkdir(parents=True)
    agent_dir.mkdir(parents=True)
    task.setup(task_dir)

    effective_base = temp_proxy_url or base_url
    write_agent_dir(agent_dir, state, effective_base, model)

    extra_args = SLIM_ARGS if slim else None
    if sandbox == "bwrap":
        argv = build_bwrap_argv(task_dir, home_dir, task.prompt, token, model, extra_args)
        env = None
        cwd = None
    elif sandbox == "none":
        argv, env = _none_mode_cmd(task_dir, agent_dir, home_dir, task.prompt, token, model, extra_args)
        cwd = str(task_dir)
    else:
        raise ValueError(f"unknown sandbox mode: {sandbox!r}")

    error = None
    stdout = ""
    stderr = ""
    exit_code: int | None = None
    t0 = time.time()
    try:
        proc = subprocess.run(
            argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
            capture_output=True, text=True, errors="replace", timeout=timeout_s,
        )
        exit_code = proc.returncode
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        if exit_code != 0:
            error = f"exit code {exit_code}"
    except subprocess.TimeoutExpired as e:
        exit_code = 124
        stdout = _as_text(e.stdout)
        stderr = _as_text(e.stderr)
        error = f"timeout after {int(timeout_s)}s"
    except Exception as e:
        error = redact(f"{type(e).__name__}: {e}", token)
    elapsed_s = round(time.time() - t0, 2)

    # store redacted output next to the sandbox for debugging (never the token)
    try:
        (sb / "run.stdout.txt").write_text(redact(stdout, token), encoding="utf-8")
        (sb / "run.stderr.txt").write_text(redact(stderr, token), encoding="utf-8")
    except OSError:
        pass

    sess = parse_sessions(agent_dir)
    usage = {
        "input": sess["input"],
        "output": sess["output"],
        "cacheRead": sess["cache_read"],
        "cacheWrite": sess["cache_write"],
    }
    cost = cost_usd(usage, prices)

    try:
        passed, detail = task.check(task_dir)
    except Exception as e:
        passed, detail = False, f"checker error: {type(e).__name__}: {e}"
    detail = redact(str(detail), token)

    total_tokens = sess["total"]
    stop_reasons = sess["stop_reasons"]
    return {
        "id": task.id,
        "passed": bool(passed),
        "detail": detail,
        "error": error,
        "exit_code": exit_code,
        "turns": sess["turns"],
        "input_tokens": sess["input"],
        "output_tokens": sess["output"],
        "cache_read_tokens": sess["cache_read"],
        "cache_write_tokens": sess["cache_write"],
        "total_tokens": total_tokens,
        "cost_usd": cost,
        "elapsed_s": elapsed_s,
        "stop_reasons": stop_reasons,
        "truncated": any(s == "length" for s in stop_reasons),
        "model_resolved": sess["model_resolved"],
        "session_jsonl": sess["session_jsonl"],
        "sandbox": str(sb),
    }


# --------------------------------------------------------------------------
# evaluation

def _suite(split: str, only: list[str] | None) -> list:
    suite = tasks.for_split(split)
    if not only:
        return suite
    ids = set(only)
    known = {t.id for t in suite}
    unknown = sorted(ids - known)
    if unknown:
        raise ValueError(f"unknown task id(s) for split {split!r}: {unknown}")
    return [t for t in suite if t.id in ids]


def evaluate(state_path: str | Path, split: str, root: str | Path, workers: int = 4,
             model: str | None = None, sandbox: str = "bwrap", temp_proxy: bool = True,
             timeout_s: int = DEFAULT_TIMEOUT_S, meter_out: bool = False,
             only: list[str] | None = None, slim: bool = False) -> dict:
    """Run the split once: one fresh sandbox per task under root/<task_id>/."""
    state_path = Path(state_path)
    state = harness_state.load_state(state_path)
    ok, reason = harness_state.validate_state(state)
    if not ok:
        raise ValueError(f"invalid harness state {state_path}: {reason}")
    if sandbox not in ("bwrap", "none"):
        raise ValueError(f"unknown sandbox mode: {sandbox!r}")
    if sandbox == "bwrap" and not BWRAP:
        raise RuntimeError("sandbox='bwrap' requested but bwrap was not found (set --sandbox none only for trusted debugging)")
    model = model or MODEL
    auth = read_nous_auth()
    token = auth["access_token"]
    base_url = auth["base_url"]
    prices = pricing(base_url, token)
    suite = _suite(split, only)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    fp = harness_state.state_fingerprint(state)
    t0 = time.time()

    proxy = TempProxy(base_url).start() if temp_proxy else None
    proxy_url = proxy.url if proxy else None
    try:
        def job(task) -> dict:
            res = run_one(task, state, model, root, sandbox=sandbox, temp_proxy_url=proxy_url,
                          base_url=base_url, timeout_s=timeout_s, token=token, prices=prices, slim=slim)
            if meter_out:
                mark = "PASS" if res["passed"] else "FAIL"
                extra = f" err={res['error']}" if res["error"] else ""
                print(f"  [{mark}] {res['id']} turns={res['turns']} tok_in={res['input_tokens']} "
                      f"tok_out={res['output_tokens']} tok_total={res['total_tokens']} "
                      f"{res['elapsed_s']}s{extra} {res['detail'][:80]}", flush=True)
            return res

        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            results = list(ex.map(job, suite))
    finally:
        proxy_stats = dict(proxy.stats) if proxy else None
        if proxy:
            proxy.stop()

    passed = sum(1 for r in results if r["passed"])
    costs = [r["cost_usd"] for r in results]
    priced = all(c is not None for c in costs)
    return {
        "split": split,
        "slim": slim,
        "state_path": str(state_path),
        "state_fingerprint": fp,
        "model": model,
        "sandbox": sandbox,
        "temp_proxy": bool(proxy_stats is not None),
        "proxy_stats": proxy_stats,
        "score": passed / len(results) if results else 0.0,
        "passed": passed,
        "total": len(results),
        "input_tokens": sum(r["input_tokens"] for r in results),
        "output_tokens": sum(r["output_tokens"] for r in results),
        "cache_read_tokens": sum(r["cache_read_tokens"] for r in results),
        "cache_write_tokens": sum(r["cache_write_tokens"] for r in results),
        "total_tokens": sum(r["total_tokens"] for r in results),
        "cost_usd": round(sum(costs), 6) if (priced and results) else (0.0 if priced else None),
        "elapsed_s": round(time.time() - t0, 1),
        "tasks": results,
    }


def evaluate_repeated(state_path: str | Path, split: str, root: str | Path, repeats: int = 2,
                      workers: int = 4, model: str | None = None, sandbox: str = "bwrap",
                      temp_proxy: bool = True, timeout_s: int = DEFAULT_TIMEOUT_S,
                      meter_out: bool = False, only: list[str] | None = None,
                      slim: bool = False) -> dict:
    """Run the split R times in separate pass-<r>/ sandboxes and aggregate."""
    root = Path(root)
    passes = [
        evaluate(state_path, split, root / f"pass-{r}", workers=workers, model=model,
                 sandbox=sandbox, temp_proxy=temp_proxy, timeout_s=timeout_s,
                 meter_out=meter_out, only=only, slim=slim)
        for r in range(max(1, repeats))
    ]
    scores = [p["score"] for p in passes]
    totals = [p["total_tokens"] for p in passes]
    costs = [p["cost_usd"] for p in passes]
    first_tasks = passes[0]["tasks"]
    agg: list[dict] = []
    for i, t0 in enumerate(first_tasks):
        ts = [p["tasks"][i] for p in passes]
        task_costs = [t["cost_usd"] for t in ts]
        agg.append({
            "id": t0["id"],
            "passed": all(t["passed"] for t in ts),
            "pass_rate": round(sum(1 for t in ts if t["passed"]) / len(ts), 3),
            "detail": next((t["detail"] for t in ts if not t["passed"]), "ok"),
            "error": next((t["error"] for t in ts if t.get("error")), None),
            "turns": int(statistics.median(t["turns"] for t in ts)),
            "input_tokens": int(statistics.median(t["input_tokens"] for t in ts)),
            "output_tokens": int(statistics.median(t["output_tokens"] for t in ts)),
            "cache_read_tokens": int(statistics.median(t["cache_read_tokens"] for t in ts)),
            "cache_write_tokens": int(statistics.median(t["cache_write_tokens"] for t in ts)),
            "total_tokens": int(statistics.median(t["total_tokens"] for t in ts)),
            "token_totals": [t["total_tokens"] for t in ts],
            "cost_usd": round(statistics.median(task_costs), 6) if all(c is not None for c in task_costs) else None,
            "elapsed_s": round(statistics.median(t["elapsed_s"] for t in ts), 2),
            "truncated": any(t.get("truncated", False) for t in ts),
            "model_resolved": next((t.get("model_resolved") for t in ts if t.get("model_resolved")), None),
            "session_jsonls": [t.get("session_jsonl") for t in ts],
            "sandbox": ts[-1]["sandbox"],
        })
    proxy_stats = None
    if passes and all(p.get("proxy_stats") for p in passes):
        proxy_stats = {k: sum(p["proxy_stats"].get(k, 0) for p in passes)
                       for k in ("requests", "injected", "had_temperature", "upstream_errors")}
    return {
        "split": split,
        "slim": slim,
        "state_path": passes[0]["state_path"],
        "state_fingerprint": passes[0]["state_fingerprint"],
        "model": passes[0]["model"],
        "sandbox": sandbox,
        "temp_proxy": passes[0]["temp_proxy"],
        "proxy_stats": proxy_stats,
        "repeats": len(passes),
        "score": round(sum(scores) / len(scores), 4),
        "scores": scores,
        "passed": round(sum(p["passed"] for p in passes) / len(passes), 2),
        "total": passes[0]["total"],
        "tokens": int(statistics.median(totals)),
        "token_totals": totals,
        "total_tokens": int(statistics.median(totals)),
        "input_tokens": int(statistics.median(p["input_tokens"] for p in passes)),
        "output_tokens": int(statistics.median(p["output_tokens"] for p in passes)),
        "cache_read_tokens": int(statistics.median(p["cache_read_tokens"] for p in passes)),
        "cache_write_tokens": int(statistics.median(p["cache_write_tokens"] for p in passes)),
        "cost_usd": round(sum(costs) / len(costs), 6) if all(c is not None for c in costs) else None,
        "elapsed_s": round(sum(p["elapsed_s"] for p in passes), 1),
        "tasks": agg,
    }


def _trim_summary(summary: dict) -> dict:
    out = dict(summary)
    keys = ("id", "passed", "pass_rate", "turns", "input_tokens", "output_tokens",
            "cache_read_tokens", "cache_write_tokens", "total_tokens", "token_totals",
            "cost_usd", "elapsed_s", "truncated", "model_resolved", "detail", "error",
            "session_jsonls", "sandbox")
    trimmed = []
    for t in summary.get("tasks", []):
        row = {k: t.get(k) for k in keys}
        row["detail"] = str(row.get("detail") or "")[:200]
        trimmed.append(row)
    out["tasks"] = trimmed
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval", help="evaluate a harness state on a split")
    e.add_argument("--split", choices=["dev", "holdout"], default="dev")
    e.add_argument("--state", type=Path, default=HERE / "gens" / "gen-0" / "harness_state.json")
    e.add_argument("--repeats", type=int, default=2)
    e.add_argument("--workers", type=int, default=4)
    e.add_argument("--out", type=Path, default=HERE / "runs" / "eval")
    e.add_argument("--limit-task", default=None, help="comma-separated task id(s) to run")
    e.add_argument("--no-temp-proxy", action="store_true",
                   help="point models.json straight at the provider (no temperature=0 injection)")
    e.add_argument("--meter", action="store_true", help="print one line per finished task")
    e.add_argument("--model", default=None)
    e.add_argument("--slim", action="store_true",
                   help="short system prompt and only the compact skill")
    e.add_argument("--sandbox", choices=["bwrap", "none"], default="bwrap",
                   help="bwrap (default); none is for trusted debugging only, no isolation")
    e.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_S, help="per-task timeout seconds")
    a = ap.parse_args(argv)
    if a.cmd != "eval":
        return 2
    only = [x.strip() for x in a.limit_task.split(",") if x.strip()] if a.limit_task else None
    try:
        summary = evaluate_repeated(
            a.state, a.split, a.out, repeats=a.repeats, workers=a.workers, model=a.model,
            sandbox=a.sandbox, temp_proxy=not a.no_temp_proxy, timeout_s=a.timeout,
            meter_out=a.meter, only=only, slim=a.slim,
        )
    except (ValueError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(_trim_summary(summary), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
