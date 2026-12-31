#!/usr/bin/env python3
"""Brute RSI loop over the Prime Agent global Continual Harness state.

Generation 0 is the baseline: every entry kind is empty and the immutable base
system prompt is untouched. At each step Prime Agent itself is run headless as a
meta-agent inside the same bwrap sandbox the evaluator uses. It gets a copy of
the incumbent ``current/harness_state.json``, a dev report and transcripts for
the three most token-expensive dev tasks, and may edit ONLY that state file.
The verification gate re-runs the dev suite (two passes, fresh sandboxes) and
keeps the candidate only if mean pass rate rises, or ties with at least 5% fewer
median total tokens. Semantically identical candidates are rejected before any
evaluation. Holdout tasks are never shown to the editor; they are evaluated at
the end to check whether dev gains transfer.

The Nous token is read at runtime from ~/.hermes/auth.json
(providers.nous.access_token). It is never printed or written to disk, and this
module NEVER calls the OAuth refresh endpoint.

Standard library only.

Usage:
  python3 rsi.py run --generations 3 --workers 4 --repeats 2 \
      [--state gens/gen-0/harness_state.json] [--model MODEL] [--out runs] \
      [--no-temp-proxy] [--max-cost-usd 5.0] [--review] [--review-rounds 3]
  python3 rsi.py eval --split dev|holdout --state PATH --repeats 2 --workers 4 \
      [--out runs/eval-<tag>] [--tag NAME] [--no-temp-proxy]
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

import harness_state
import prime_eval
import tasks

HERE = Path(__file__).resolve().parent
DEFAULT_STATE = HERE / "gens" / "gen-0" / "harness_state.json"
DEFAULT_OUT = HERE / "runs"
DEFAULT_MAX_COST_USD = 5.0
GATE_TOKEN_FACTOR = 0.95

META_TASK = """\
This directory contains `current/harness_state.json` (the mutable Prime Agent global Continual
Harness state, schema 1, entries keyed by kind prompt|memory|skill|subagent|factory, entry fields
id, kind, title, content, path, scope, reference, arguments, metadata, source, created_at,
updated_at, version), read-only `report.json` (16 dev task instructions, pass/fail, turns, token
usage and cost totals), and `transcripts/*.json` (full session JSONL of the 3 most
token-expensive dev tasks).

Edit ONLY `current/harness_state.json` in place (use the python REPL to read/edit/write it). Keep
schema 1 and the exact entry schema; allowed kinds prompt, memory, skill, subagent; leave factory
empty. Keep existing required fields on any entry you create/update.

How edits take effect (verified): on every headless session the global entries are merged into a
`harness_digest` message rendered as `- [global:<id>] <title> (<path>, v<version>): <content>`;
content is truncated at 140 characters and only the top 3 entries per kind appear. Every word is
re-sent every turn of every task, so keep entries short (lead with the instruction in the first
140 chars) and minimal. Caps enforced by validator: each content <= 200 words, total across all
entries <= 400 words, <= 5 entries per kind, <= 12 entries total.

Goal: reduce median total tokens (prompt + completion) on the dev suite without lowering pass
rate, by shaping general shell-agent workflow behavior (fewer tool calls, combine
inspect+write+verify in one python heredoc, print short summaries, clean scratch files when a
task requires a clean working directory, verify output before finishing, avoid re-checking). Do
not hardcode task-specific answers. Do not edit the base system prompt, tasks, checkers, or code.

The verification gate re-runs the dev suite and keeps your edit only if mean dev pass rate rises
OR ties with at least 5% fewer median total tokens. Byte/semantic no-op edits are rejected before
evaluation. When done editing, reply with one short sentence and no tool calls."""


# --------------------------------------------------------------------------
# gate and candidate checks

def gate_accepted(cur_score: float, cur_tokens: int, new_score: float, new_tokens: int) -> bool:
    """Accept if mean dev score rises, or ties with at least 5% fewer median tokens."""
    if new_score > cur_score + 1e-9:
        return True
    if new_score >= cur_score - 1e-9 and new_tokens <= cur_tokens * GATE_TOKEN_FACTOR:
        return True
    return False


def _load_candidate(path: Path) -> tuple[dict | None, str]:
    """Parse and schema-validate a candidate file. Returns (state_or_None, reason)."""
    p = Path(path)
    if not p.is_file():
        return None, "candidate file missing"
    try:
        state = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        return None, f"candidate JSON unparseable: {type(e).__name__}: {e}"
    ok, why = harness_state.validate_state(state)
    if not ok:
        return None, f"validation failed: {why}"
    return state, "ok"


def scrub_token(path: str | Path, token: str) -> int:
    """Replace any occurrence of the token string in files under `path`. Returns count."""
    if not token:
        return 0
    p = Path(path)
    needle = token.encode("utf-8")
    if not p.exists():
        return 0
    files = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file() and not f.is_symlink()]
    count = 0
    for f in files:
        try:
            data = f.read_bytes()
        except OSError:
            continue
        if needle in data:
            n = data.count(needle)
            try:
                f.write_bytes(data.replace(needle, b"[REDACTED]"))
                count += n
            except OSError:
                pass
    return count


# --------------------------------------------------------------------------
# meta workspace and meta run

class _MetaTask:
    """Duck-typed task for prime_eval.run_one: copies the meta workspace into the sandbox."""

    id = "meta"

    def __init__(self, workspace: Path, prompt: str = META_TASK):
        self.workspace = Path(workspace)
        self.prompt = prompt

    def setup(self, task_dir: Path) -> None:
        for item in sorted(self.workspace.iterdir()):
            dst = Path(task_dir) / item.name
            if item.is_dir():
                shutil.copytree(item, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(item, dst)

    def check(self, task_dir: Path) -> tuple[bool, str]:
        return True, "ok"


def _dev_report(dev_eval: dict) -> dict:
    """Compact dev-suite report shown to the meta-agent (no holdout data)."""
    def _instruction(tid: str) -> str:
        t = tasks.BY_ID.get(tid)
        return getattr(t, "prompt", "") if t is not None else ""

    rows = []
    for t in dev_eval.get("tasks") or []:
        rows.append({
            "id": t["id"],
            "instruction": _instruction(t["id"]),
            "passed": bool(t.get("passed")),
            "pass_rate": t.get("pass_rate"),
            "detail": str(t.get("detail") or "")[:200],
            "turns": t.get("turns"),
            "input_tokens": t.get("input_tokens"),
            "output_tokens": t.get("output_tokens"),
            "cache_read_tokens": t.get("cache_read_tokens"),
            "cache_write_tokens": t.get("cache_write_tokens"),
            "total_tokens": t.get("total_tokens"),
            "token_totals": t.get("token_totals"),
            "cost_usd": t.get("cost_usd"),
            "elapsed_s": t.get("elapsed_s"),
            "truncated": bool(t.get("truncated")),
        })
    repeats = int(dev_eval.get("repeats") or 1)
    cost = dev_eval.get("cost_usd")
    return {
        "suite": dev_eval.get("split", "dev"),
        "repeats": repeats,
        "score": dev_eval.get("score"),
        "passed": dev_eval.get("passed"),
        "total": dev_eval.get("total"),
        "median_total_tokens": dev_eval.get("tokens"),
        "token_totals_by_repeat": dev_eval.get("token_totals") or [],
        "input_tokens": dev_eval.get("input_tokens"),
        "output_tokens": dev_eval.get("output_tokens"),
        "cache_read_tokens": dev_eval.get("cache_read_tokens"),
        "cache_write_tokens": dev_eval.get("cache_write_tokens"),
        "cost_usd_per_pass": cost,
        "cost_usd_total": round(cost * repeats, 6) if cost is not None else None,
        "tasks": rows,
    }


def build_meta_workspace(meta_dir: str | Path, incumbent_state: str | Path, dev_eval: dict,
                         token: str = "") -> Path:
    """Create meta-g/: current/harness_state.json, report.json, transcripts/<task_id>.json."""
    meta_dir = Path(meta_dir)
    meta_dir.mkdir(parents=True, exist_ok=True)
    cur = meta_dir / "current"
    cur.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(incumbent_state), cur / "harness_state.json")
    report = _dev_report(dev_eval)
    (meta_dir / "report.json").write_text(
        prime_eval.redact(json.dumps(report, indent=1), token) + "\n", encoding="utf-8")
    tdir = meta_dir / "transcripts"
    if tdir.exists():
        shutil.rmtree(tdir)
    tdir.mkdir(parents=True)
    top = sorted(dev_eval.get("tasks") or [],
                 key=lambda t: -int(t.get("total_tokens") or 0))[:3]
    for t in top:
        paths = [p for p in (t.get("session_jsonls") or []) if p]
        src = next((Path(p) for p in paths if Path(p).is_file()), None)
        if src is None:
            continue
        raw = src.read_text(encoding="utf-8", errors="replace")
        (tdir / f"{t['id']}.json").write_text(prime_eval.redact(raw, token), encoding="utf-8")
    return meta_dir


def run_meta_agent(meta_dir: str | Path, model: str, root: str | Path, *,
                   temp_proxy: bool = True, timeout_s: int = prime_eval.DEFAULT_TIMEOUT_S,
                   auth: dict | None = None, prices: dict | None = None) -> dict:
    """Run Prime Agent headless on the meta workspace inside bwrap.

    The meta agent's own agent dir gets an empty GEN0_STATE so its digest has no
    candidate entries; the candidate state is only a data file in the workspace.
    Copies the edited current/harness_state.json back into meta_dir (if present),
    scrubs any token occurrence, and returns prime_eval.run_one's result plus
    task_dir, candidate_path/candidate_present, workspace_state_path,
    proxy_stats and token_redactions.
    """
    meta_dir = Path(meta_dir)
    root = Path(root)
    if auth is None:
        auth = prime_eval.read_nous_auth()
    token = auth["access_token"]
    base_url = auth["base_url"]
    if prices is None:
        prices = prime_eval.pricing(base_url, token, model)
    if not prime_eval.BWRAP:
        raise RuntimeError("bwrap not found; the meta run requires bwrap isolation")
    task = _MetaTask(meta_dir)
    proxy = prime_eval.TempProxy(base_url).start() if temp_proxy else None
    try:
        res = prime_eval.run_one(
            task, harness_state.gen0_state(), model, root, sandbox="bwrap",
            temp_proxy_url=proxy.url if proxy else None, base_url=base_url,
            timeout_s=timeout_s, token=token, prices=prices,
        )
        proxy_stats = dict(proxy.stats) if proxy else None
    finally:
        if proxy:
            proxy.stop()
    task_dir = Path(res["sandbox"]) / "task"
    redactions = scrub_token(Path(res["sandbox"]), token) + scrub_token(meta_dir, token)
    res["task_dir"] = str(task_dir)
    res["meta_dir"] = str(meta_dir)
    res["proxy_stats"] = proxy_stats
    res["token_redactions"] = redactions
    edited = task_dir / "current" / "harness_state.json"
    res["candidate_path"] = str(edited)
    res["candidate_present"] = edited.is_file()
    if edited.is_file():
        dst = meta_dir / "current" / "harness_state.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(edited.read_bytes())
        res["workspace_state_path"] = str(dst)
    return res


# --------------------------------------------------------------------------
# snapshots and helpers

def _meta_snapshot(res: dict | None, error: str | None = None) -> dict:
    res = res or {}
    return {
        "turns": res.get("turns", 0),
        "input_tokens": res.get("input_tokens", 0),
        "output_tokens": res.get("output_tokens", 0),
        "total_tokens": res.get("total_tokens", 0),
        "cache_read_tokens": res.get("cache_read_tokens", 0),
        "cache_write_tokens": res.get("cache_write_tokens", 0),
        "cost_usd": res.get("cost_usd"),
        "elapsed_s": res.get("elapsed_s"),
        "stop_reasons": list(res.get("stop_reasons") or []),
        "error": error if error is not None else res.get("error"),
        "session_jsonl": res.get("session_jsonl"),
    }


def _dev_snapshot(d: dict) -> dict:
    out = {k: d.get(k) for k in (
        "score", "scores", "passed", "total", "tokens", "token_totals",
        "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens",
        "cost_usd", "elapsed_s", "repeats", "state_fingerprint")}
    out["tasks"] = [{
        "id": t["id"],
        "passed": t["passed"],
        "pass_rate": t.get("pass_rate"),
        "turns": t.get("turns"),
        "input_tokens": t.get("input_tokens"),
        "output_tokens": t.get("output_tokens"),
        "cache_read_tokens": t.get("cache_read_tokens"),
        "total_tokens": t.get("total_tokens"),
        "token_totals": t.get("token_totals"),
        "cost_usd": t.get("cost_usd"),
        "elapsed_s": t.get("elapsed_s"),
        "truncated": bool(t.get("truncated", False)),
        "detail": str(t.get("detail") or "")[:200],
    } for t in d.get("tasks") or []]
    return out


def _eval_cost_total(ev: dict) -> float | None:
    c = ev.get("cost_usd")
    if c is None:
        return None
    return float(c) * max(1, int(ev.get("repeats") or 1))


def _eval_tokens_total(ev: dict) -> int:
    tt = ev.get("token_totals") or []
    if tt:
        return int(sum(int(x) for x in tt))
    return int(ev.get("total_tokens") or 0) * max(1, int(ev.get("repeats") or 1))


def _write_history(root: Path, history: list) -> None:
    (root / "history.json").write_text(json.dumps(history, indent=1) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# optional candidate review

def _review_brief(inc_state: dict, cur_dev: dict, diff: str) -> str:
    counts = ", ".join(f"{kind}={len(inc_state['entries'].get(kind, {}))}"
                       for kind in harness_state.KINDS)
    fields = ", ".join(harness_state.REQUIRED_ENTRY_FIELDS)
    return f"""\
Goal: reduce median total dev tokens (prompt + completion) without lowering the dev pass rate.
Use general shell-agent workflow advice: combine inspection, edits, and verification where useful;
keep tool output short; clean up scratch files when required; avoid redundant checks. Each turn
resends the digest, which shows at most three entries per kind and truncates content at 140
characters. Keep entries short and lead with the actionable instruction.

Incumbent: schema {inc_state['schema']}; entry counts: {counts}.
Incumbent dev mean pass rate: {cur_dev['score']:.1%}; median total tokens: {cur_dev['tokens']}.

Validation rules:
- Edit only the candidate harness_state.json. Keep schema {harness_state.SCHEMA} and the exact
  entry format. Allowed kinds are prompt, memory, skill, and subagent; leave factory empty.
- Each entry needs {fields}; scope is optional.
- Content limits: <= {harness_state.MAX_ENTRY_WORDS} words per entry,
  <= {harness_state.MAX_TOTAL_WORDS} words total, <= {harness_state.MAX_ENTRIES_PER_KIND} entries
  per kind, and <= {harness_state.MAX_ENTRIES_TOTAL} entries total.
- No edits to the base system prompt, tasks, checkers, or code. No hardcoded task answers.
- Work only from the supplied state and diff. Do not call tools or access holdout data.

Initial candidate diff vs. incumbent (context only; judge the current state on later rounds):
{diff}"""


def _run_candidate_review(cand_path: Path, brief: str, root: Path, *, generation: int,
                          rounds: int, timeout_s: int, token: str, incumbent_fp: str,
                          budget_usd: float) -> tuple[dict | None, str, str, dict]:
    """Use the same bounded engine as the CLI, but never look outside this review's output."""
    import prime_review

    review_dir = Path(tempfile.mkdtemp(prefix=f"review-gen-{generation}-", dir=root))
    approved = review_dir / "approved.json"
    ledger = review_dir / "attempts.jsonl"
    snapshot = {"directory": str(review_dir), "total_cost_usd": None,
                "known_cost_usd": 0.0, "total_tokens": 0}
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", prefix="rsi-review-",
                                         suffix=".txt") as brief_file:
            brief_file.write(prime_eval.redact(brief, token))
            brief_file.flush()
            result = prime_review.run_review(
                cand_path, Path(brief_file.name), approved_output=approved, ledger_path=ledger,
                max_rounds=rounds, attempt_timeout=min(timeout_s, 300), model_tier="elephant",
                allow_nonfree=True, budget_usd=budget_usd, global_ledger=True, secret=token)
        metrics = result.summary()
        snapshot.update({k: metrics[k] for k in ("total_cost_usd", "known_cost_usd", "total_tokens")})
        (review_dir / "summary.json").write_text(json.dumps(metrics, indent=1) + "\n", encoding="utf-8")
        if not result.approved:
            return None, result.status, result.error, snapshot
        if result.approved_path != str(approved) or not approved.is_file() or approved.is_symlink():
            return None, "review-error", "review did not produce its explicit approval file", snapshot
        data = approved.read_bytes()
        state = prime_review.parse_state(data.decode("utf-8"))
        if token and token in json.dumps(state, ensure_ascii=False):
            approved.unlink()
            return None, "review-error", "approved state contained a credential", snapshot
        if harness_state.state_fingerprint(state) == incumbent_fp:
            return None, "rejected-noop", "approved state fingerprint equals incumbent", snapshot
        with tempfile.TemporaryDirectory(dir=cand_path.parent) as tmp:
            staged = Path(tmp) / cand_path.name
            staged.write_bytes(data)
            staged.replace(cand_path)
        return state, "review-approved", "", snapshot
    except (OSError, ValueError, RecursionError):
        # If final output failed after attempts ran, recover the recorded charges.
        try:
            rows = [prime_review.strict_json(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
            snapshot["known_cost_usd"] = sum(a["known_cost_usd"] for a in rows)
            snapshot["total_tokens"] = sum(a["tokens_total"] for a in rows)
        except (OSError, ValueError, TypeError, KeyError):
            pass
        return None, "review-error", "review setup, ledger, or approved state invalid", snapshot


# --------------------------------------------------------------------------
# the loop

def run(generations: int = 3, workers: int = 4, repeats: int = 2, model: str | None = None,
        out: str | Path | None = None, state_path: str | Path | None = None,
        temp_proxy: bool = True, max_cost_usd: float = DEFAULT_MAX_COST_USD,
        timeout_s: int = prime_eval.DEFAULT_TIMEOUT_S, *, review: bool = False,
        review_rounds: int = 3) -> dict:
    if review:
        import prime_review

        prime_review.validate_limits(review_rounds, prime_review.DEFAULT_MAX_RETRIES, min(timeout_s, 300))
        if not math.isfinite(max_cost_usd) or max_cost_usd < 0:
            raise ValueError("--max-cost-usd must be finite and nonnegative with --review")
        workers = min(max(1, workers), 4)
    auth = prime_eval.read_nous_auth()
    token = auth["access_token"]
    base_url = auth["base_url"]
    effective_model = model or prime_eval.MODEL
    prices = prime_eval.pricing(base_url, token, effective_model)
    if not prime_eval.BWRAP:
        raise RuntimeError("bwrap not found; this loop requires bwrap isolation")

    src_state = Path(state_path) if state_path else DEFAULT_STATE
    if not src_state.is_file():
        raise ValueError(f"baseline harness state not found: {src_state}")
    try:
        base_state = harness_state.load_state(src_state)
    except Exception as e:
        raise ValueError(f"baseline harness state unparseable: {src_state}: {e}") from None
    ok, why = harness_state.validate_state(base_state)
    if not ok:
        raise ValueError(f"baseline harness state invalid: {src_state}: {why}")

    out = Path(out) if out else DEFAULT_OUT
    stamp = time.strftime("%Y%m%d-%H%M%S")
    if review:
        out.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix=f"rsi-{stamp}-", dir=out))
    else:
        root = out / f"rsi-{stamp}"
    gens = root / "gens"
    (gens / "gen-0").mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_state, gens / "gen-0" / "harness_state.json")

    spent = {"usd": 0.0, "all_priced": True}
    totals = {"meta_cost_usd": 0.0, "meta_tokens": 0, "dev_cost_usd": 0.0, "dev_tokens": 0,
              "holdout_cost_usd": 0.0, "holdout_tokens": 0}
    review_known = 0.0
    review_tokens = 0
    review_all_priced = True

    def charge(cost: float | None) -> None:
        if cost is None:
            spent["all_priced"] = False
        else:
            spent["usd"] += float(cost)

    print(f"== gen 0 (baseline) on dev, {repeats} repeats ==", flush=True)
    base_dev = prime_eval.evaluate_repeated(
        gens / "gen-0" / "harness_state.json", "dev", root / "eval" / "gen-0-dev",
        repeats=repeats, workers=workers, model=effective_model, sandbox="bwrap",
        temp_proxy=temp_proxy, timeout_s=timeout_s, meter_out=True)
    charge(_eval_cost_total(base_dev))
    totals["dev_cost_usd"] += _eval_cost_total(base_dev) or 0.0
    totals["dev_tokens"] += _eval_tokens_total(base_dev)
    best = {"gen": 0, "dev": base_dev}
    history: list[dict] = [{
        "generation": 0, "status": "baseline", "id": "gen-0", "meta": None,
        "dev": _dev_snapshot(base_dev), "holdout": None,
        "tokens_before": None, "tokens_after": base_dev["tokens"],
    }]
    _write_history(root, history)
    budget_hit = False

    for g in range(1, generations + 1):
        cur_dev = best["dev"]
        cur_tokens = cur_dev["tokens"]
        cur_score = cur_dev["score"]
        incumbent_path = gens / f"gen-{best['gen']}" / "harness_state.json"

        if spent["usd"] >= max_cost_usd:
            budget_hit = True
            reason = f"cumulative provider cost ${spent['usd']:.4f} >= cap ${max_cost_usd:.2f}"
            print(f"== gen {g}: not started, budget cap ({reason}) ==", flush=True)
            history.append({
                "generation": g, "status": "budget-cap", "id": f"gen-{g}", "meta": None,
                "dev": None, "holdout": None, "reason": reason,
                "tokens_before": cur_tokens, "tokens_after": None,
            })
            _write_history(root, history)
            break

        meta_dir = root / f"meta-{g}"
        build_meta_workspace(meta_dir, incumbent_path, cur_dev, token)
        print(f"== gen {g}: meta-agent edits copy of gen-{best['gen']} ==", flush=True)
        meta_err = None
        res = None
        try:
            res = run_meta_agent(meta_dir, effective_model, root / "meta-runs" / f"gen-{g}",
                                 temp_proxy=temp_proxy, timeout_s=timeout_s,
                                 auth=auth, prices=prices)
        except Exception as e:
            meta_err = prime_eval.redact(f"{type(e).__name__}: {e}", token)
        if res is not None:
            m_cost = res.get("cost_usd")
            charge(m_cost)
            totals["meta_cost_usd"] += m_cost or 0.0
            totals["meta_tokens"] += int(res.get("total_tokens") or 0)
            meta_snap = _meta_snapshot(res, error=meta_err or res.get("error"))
        else:
            meta_snap = _meta_snapshot(None, error=meta_err)

        cand_dir = gens / f"gen-{g}"
        cand_dir.mkdir(parents=True, exist_ok=True)
        cand_path = cand_dir / "harness_state.json"
        src_cand = meta_dir / "current" / "harness_state.json"
        if res is not None and res.get("candidate_present") and src_cand.is_file():
            shutil.copy2(src_cand, cand_path)
            scrub_token(cand_path, token)

        cand_state, why = _load_candidate(cand_path)
        if cand_state is None:
            print(f"  candidate rejected before eval: {why}", flush=True)
            history.append({
                "generation": g, "status": "rejected-invalid", "id": f"gen-{g}",
                "meta": meta_snap, "dev": None, "holdout": None, "reason": why,
                "tokens_before": cur_tokens, "tokens_after": None,
            })
            _write_history(root, history)
            continue

        inc_state = harness_state.load_state(incumbent_path)
        inc_fp = harness_state.state_fingerprint(inc_state)
        cand_fp = harness_state.state_fingerprint(cand_state)
        if cand_fp == inc_fp:
            reason = "candidate fingerprint equals incumbent"
            print("  candidate rejected: no-op (fingerprint equal to incumbent)", flush=True)
            history.append({
                "generation": g, "status": "rejected-noop", "id": f"gen-{g}",
                "meta": meta_snap, "dev": None, "holdout": None, "reason": reason,
                "tokens_before": cur_tokens, "tokens_after": None,
            })
            _write_history(root, history)
            continue

        diff = harness_state.diff_state_text(
            inc_state, cand_state,
            fromfile=f"gen-{best['gen']}/harness_state.json",
            tofile=f"gen-{g}/harness_state.json")
        review_snap = None
        if review and spent["usd"] < max_cost_usd:
            reviewed, status, reason, review_snap = _run_candidate_review(
                cand_path, _review_brief(inc_state, cur_dev, diff), root, generation=g,
                rounds=review_rounds, timeout_s=timeout_s, token=token, incumbent_fp=inc_fp,
                budget_usd=max_cost_usd - spent["usd"])
            known = review_snap["known_cost_usd"]
            charge(known)
            if review_snap["total_cost_usd"] is None:
                charge(None)
                review_all_priced = False
            review_known += known
            review_tokens += review_snap["total_tokens"]
            review_snap["status"] = status
            # Compare within the review loop too: representing the remaining budget
            # and adding the charges back can round in opposite directions.
            if status == "budget-cap":
                budget_hit = True
            if reviewed is None:
                print(f"  {status}: gen {g}: {reason}", flush=True)
                history.append({
                    "generation": g, "status": status, "id": f"gen-{g}",
                    "meta": meta_snap, "dev": None, "holdout": None, "reason": reason,
                    "review": review_snap, "tokens_before": cur_tokens, "tokens_after": None,
                })
                _write_history(root, history)
                if budget_hit:
                    break
                continue
            print(f"review-approved: gen {g}", flush=True)
            diff = harness_state.diff_state_text(
                inc_state, reviewed,
                fromfile=f"gen-{best['gen']}/harness_state.json",
                tofile=f"gen-{g}/harness_state.json")
        (root / f"diff-gen-{g}.patch").write_text(diff, encoding="utf-8")

        if spent["usd"] >= max_cost_usd:
            budget_hit = True
            phase = "review" if review and review_snap is None else "dev evaluation"
            reason = (f"cumulative provider cost ${spent['usd']:.4f} >= cap ${max_cost_usd:.2f} "
                      f"before {phase}")
            print(f"  candidate not evaluated: budget cap ({reason})", flush=True)
            history.append({
                "generation": g, "status": "budget-cap", "id": f"gen-{g}",
                "meta": meta_snap, "dev": None, "holdout": None, "reason": reason,
                "tokens_before": cur_tokens, "tokens_after": None,
                **({"review": review_snap} if review_snap else {}),
            })
            _write_history(root, history)
            break

        print(f"== gen {g}: verification gate on dev, {repeats} repeats ==", flush=True)
        cand_dev = prime_eval.evaluate_repeated(
            cand_path, "dev", root / "eval" / f"gen-{g}-dev", repeats=repeats, workers=workers,
            model=effective_model, sandbox="bwrap", temp_proxy=temp_proxy,
            timeout_s=timeout_s, meter_out=True)
        charge(_eval_cost_total(cand_dev))
        totals["dev_cost_usd"] += _eval_cost_total(cand_dev) or 0.0
        totals["dev_tokens"] += _eval_tokens_total(cand_dev)
        accept = gate_accepted(cur_score, cur_tokens, cand_dev["score"], cand_dev["tokens"])
        status = "accepted" if accept else "rejected-no-gain"
        print(f"  {status}: dev {cur_score:.3f} -> {cand_dev['score']:.3f}, "
              f"median tokens {cur_tokens} -> {cand_dev['tokens']} {cand_dev['token_totals']}",
              flush=True)
        history.append({
            "generation": g, "status": status, "id": f"gen-{g}", "meta": meta_snap,
            "dev": _dev_snapshot(cand_dev), "holdout": None, "reason": None,
            "tokens_before": cur_tokens, "tokens_after": cand_dev["tokens"],
            **({"review": review_snap} if review_snap else {}),
        })
        if accept:
            best = {"gen": g, "dev": cand_dev}
        _write_history(root, history)

    holdout_status = "evaluated"
    hold_best = None
    hold_base = None
    if spent["usd"] >= max_cost_usd or budget_hit:
        holdout_status = "budget-cap"
        budget_hit = True
        print(f"== holdout not started: budget cap (${spent['usd']:.4f} >= ${max_cost_usd:.2f}) ==",
              flush=True)
    else:
        print(f"== holdout evaluation (never seen by the meta-agent), {repeats} repeats ==",
              flush=True)
        hold_best = prime_eval.evaluate_repeated(
            gens / f"gen-{best['gen']}" / "harness_state.json", "holdout",
            root / "eval" / "holdout-best", repeats=repeats, workers=workers,
            model=effective_model, sandbox="bwrap", temp_proxy=temp_proxy,
            timeout_s=timeout_s, meter_out=True)
        charge(_eval_cost_total(hold_best))
        totals["holdout_cost_usd"] += _eval_cost_total(hold_best) or 0.0
        totals["holdout_tokens"] += _eval_tokens_total(hold_best)
        if best["gen"] == 0:
            hold_base = hold_best
        elif spent["usd"] >= max_cost_usd:
            holdout_status = "budget-cap"
            budget_hit = True
            print("== holdout gen-0 baseline not started: budget cap ==", flush=True)
        else:
            hold_base = prime_eval.evaluate_repeated(
                gens / "gen-0" / "harness_state.json", "holdout",
                root / "eval" / "holdout-gen-0", repeats=repeats, workers=workers,
                model=effective_model, sandbox="bwrap", temp_proxy=temp_proxy,
                timeout_s=timeout_s, meter_out=True)
            charge(_eval_cost_total(hold_base))
            totals["holdout_cost_usd"] += _eval_cost_total(hold_base) or 0.0
            totals["holdout_tokens"] += _eval_tokens_total(hold_base)

    cost_totals = {
        "meta_cost_usd": round(totals["meta_cost_usd"], 6),
        "meta_tokens": totals["meta_tokens"],
        "dev_eval_cost_usd": round(totals["dev_cost_usd"], 6),
        "dev_eval_tokens": totals["dev_tokens"],
        "holdout_eval_cost_usd": round(totals["holdout_cost_usd"], 6),
        "holdout_eval_tokens": totals["holdout_tokens"],
        "total_cost_usd": round(spent["usd"], 6) if review else round(totals["meta_cost_usd"]
                                + totals["dev_cost_usd"] + totals["holdout_cost_usd"], 6),
        "total_tokens": totals["meta_tokens"] + totals["dev_tokens"] + totals["holdout_tokens"] + review_tokens,
        "all_priced": spent["all_priced"],
        "note": ("known costs only: Nous list prices for editor/eval, session-reported for review"
                 if review else "computed from Nous provider list prices, not a bill"),
    }
    if review:
        cost_totals.update(review_cost_usd=round(review_known, 6) if review_all_priced else None,
                           review_known_cost_usd=round(review_known, 6), review_tokens=review_tokens)
    summary = {
        "root": str(root),
        "model": effective_model,
        "generations_requested": generations,
        "repeats": repeats,
        "workers": workers,
        "max_cost_usd": max_cost_usd,
        "budget_cap_hit": budget_hit,
        "best_gen": best["gen"],
        "dev_baseline": _dev_snapshot(base_dev),
        "dev_best": _dev_snapshot(best["dev"]),
        "holdout_status": holdout_status,
        "holdout_baseline": _dev_snapshot(hold_base) if hold_base is not None else None,
        "holdout_best": _dev_snapshot(hold_best) if hold_best is not None else None,
        "history": history,
        "cost_totals": cost_totals,
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    _write_report(root, summary)
    print(f"\nReport: {root / 'report.md'}", flush=True)
    return summary


# --------------------------------------------------------------------------
# report

def _score_cell(d: dict) -> str:
    total = int(d.get("total") or 0)
    scores = d.get("scores") or []
    passes = ", ".join(f"{int(round(s * total))}/{total}" for s in scores)
    if scores:
        mean = sum(scores) / len(scores)
        if len(set(scores)) > 1:
            passes += f" ({mean * 100:.1f}%)"
    return passes or "n/a"


def _tokens_cell(d: dict) -> str:
    tt = d.get("token_totals") or []
    med = d.get("tokens")
    med_s = f"{int(med):,}" if med is not None else "n/a"
    if tt:
        return f"{' / '.join(f'{int(t):,}' for t in tt)} -> {med_s}"
    return med_s


def _cost_cell(d: dict) -> str:
    c = d.get("cost_usd")
    return "n/a" if c is None else f"${c:.6f}"


def _decision_label(h: dict) -> str:
    st = h["status"]
    if st == "baseline":
        return "Baseline"
    if st == "accepted":
        tb, ta = h.get("tokens_before"), h.get("tokens_after")
        if tb and ta is not None and tb > 0:
            pct = (ta - tb) / tb * 100
            return f"Accepted, {pct:+.1f}%"
        return "Accepted"
    return {
        "rejected-no-gain": "Rejected, no gain",
        "rejected-noop": "Rejected, no-op",
        "rejected-invalid": "Rejected, invalid",
        "budget-cap": "Not started (budget cap)",
    }.get(st, st)


def _row(label: str, d: dict | None) -> str:
    if not d:
        return f"| {label} | n/a | n/a | n/a |"
    return f"| {label} | {_score_cell(d)} | {_tokens_cell(d)} | {_cost_cell(d)} |"


def _write_report(root: Path, s: dict) -> None:
    hist = s.get("history") or []
    lines = [
        f"# Prime Agent RSI run {root.name}",
        "",
        f"- model: `{s['model']}`",
        f"- generations requested: {s['generations_requested']} (best accepted: gen-{s['best_gen']})",
        f"- repeats: {s['repeats']}; workers: {s['workers']}",
        f"- budget cap: ${s['max_cost_usd']:.2f} (hit: {'yes' if s.get('budget_cap_hit') else 'no'})",
        "",
        "## Dev (verification gate)",
        "",
        "| Dev generation | Decision vs incumbent | Passes | Tokens by pass -> median | Cost/pass | Editor tokens |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for h in hist:
        d = h.get("dev")
        m = h.get("meta")
        mt = f"{int(m.get('total_tokens') or 0):,}" if m else "-"
        label = f"gen-{h['generation']}"
        decision = _decision_label(h)
        if h.get("reason") and not d:
            decision += f": {h['reason']}"
        if d:
            lines.append(f"| {label} | {decision} | {_score_cell(d)} | {_tokens_cell(d)} | "
                         f"{_cost_cell(d)} | {mt} |")
        else:
            lines.append(f"| {label} | {decision} | n/a | n/a | n/a | {mt} |")

    lines += ["", "## Holdout (not shown to the meta-agent)", ""]
    if s.get("holdout_best") is None:
        lines.append(f"Holdout was not evaluated: {s.get('holdout_status')}.")
    else:
        lines += [
            "| Holdout harness | Passes (mean pass rate) | Tokens by pass -> median | Cost/pass |",
            "| --- | --- | ---: | ---: |",
            _row("gen-0 baseline", s.get("holdout_baseline")),
            _row(f"gen-{s['best_gen']} best", s.get("holdout_best")),
        ]

    lines += [
        "",
        "## Dev best vs baseline",
        "",
        "| Harness | Passes (mean pass rate) | Tokens by pass -> median | Cost/pass |",
        "| --- | --- | ---: | ---: |",
        _row("gen-0 baseline", s.get("dev_baseline")),
        _row(f"gen-{s['best_gen']} best", s.get("dev_best")),
    ]

    lines += [
        "",
        "## Editor (meta) runs",
        "",
        "| Gen | Turns | Input tokens | Output tokens | Total tokens | Cost | Elapsed | Stop reasons | Error |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for h in hist:
        m = h.get("meta")
        if not m:
            continue
        cost = "n/a" if m.get("cost_usd") is None else f"${m['cost_usd']:.6f}"
        lines.append(
            f"| gen-{h['generation']} | {m.get('turns', '-')} | "
            f"{int(m.get('input_tokens') or 0):,} | {int(m.get('output_tokens') or 0):,} | "
            f"{int(m.get('total_tokens') or 0):,} | {cost} | {m.get('elapsed_s', '-')}s | "
            f"{', '.join(m.get('stop_reasons') or []) or '-'} | {m.get('error') or '-'} |")

    ct = s.get("cost_totals") or {}
    review_rows = []
    if "review_tokens" in ct:
        cost = _cost_cell({"cost_usd": ct["review_cost_usd"]})
        if ct["review_cost_usd"] is None:
            cost = f"unknown (${ct['review_known_cost_usd']:.6f} reported)"
        review_rows.append(f"| candidate review | {ct['review_tokens']:,} | {cost} |")
    lines += [
        "",
        ("## Cost totals (known charges, not a bill)" if "review_tokens" in ct
         else "## Cost totals (Nous list prices, not a bill)"),
        "",
        "| Item | Tokens | Cost |",
        "| --- | ---: | ---: |",
        f"| meta/search overhead | {int(ct.get('meta_tokens') or 0):,} | "
        f"${float(ct.get('meta_cost_usd') or 0.0):.6f} |",
        f"| dev evaluations | {int(ct.get('dev_eval_tokens') or 0):,} | "
        f"${float(ct.get('dev_eval_cost_usd') or 0.0):.6f} |",
        f"| holdout evaluations | {int(ct.get('holdout_eval_tokens') or 0):,} | "
        f"${float(ct.get('holdout_eval_cost_usd') or 0.0):.6f} |",
        *review_rows,
        f"| total | {int(ct.get('total_tokens') or 0):,} | "
        f"${float(ct.get('total_cost_usd') or 0.0):.6f} |",
        "",
        "Per-pass savings exclude this search and verification overhead. Per-task details are in "
        "`history.json`; `summary.json` includes holdout per-task details; evaluated candidate diffs "
        "are in `diff-gen-*.patch`.",
        "",
    ]
    (root / "report.md").write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------
# CLI

def _compact_eval(out: dict) -> dict:
    keys = ("split", "state_path", "state_fingerprint", "model", "repeats", "score", "scores",
            "passed", "total", "tokens", "token_totals", "total_tokens", "input_tokens",
            "output_tokens", "cache_read_tokens", "cache_write_tokens", "cost_usd",
            "elapsed_s", "proxy_stats")
    res = {k: out.get(k) for k in keys}
    res["tasks"] = [{
        "id": t.get("id"), "passed": t.get("passed"), "pass_rate": t.get("pass_rate"),
        "turns": t.get("turns"), "total_tokens": t.get("total_tokens"),
        "cost_usd": t.get("cost_usd"), "detail": str(t.get("detail") or "")[:160],
    } for t in out.get("tasks") or []]
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the RSI loop")
    r.add_argument("--generations", type=int, default=3)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--repeats", type=int, default=2,
                   help="dev/holdout passes per evaluation (median tokens, mean score)")
    r.add_argument("--state", type=Path, default=DEFAULT_STATE,
                   help="baseline harness_state.json (default gens/gen-0/harness_state.json)")
    r.add_argument("--model", default=None)
    r.add_argument("--out", type=Path, default=DEFAULT_OUT)
    r.add_argument("--no-temp-proxy", action="store_true",
                   help="point models.json straight at the provider (no temperature=0 injection)")
    r.add_argument("--max-cost-usd", type=float, default=DEFAULT_MAX_COST_USD,
                   help="stop before starting new work once cumulative computed cost reaches this cap")
    r.add_argument("--timeout", type=int, default=prime_eval.DEFAULT_TIMEOUT_S,
                   help="per-session timeout seconds")
    r.add_argument("--review", action="store_true", default=False,
                   help="use Goldfish review and paid Nous revision before dev; cap workers at four")
    r.add_argument("--review-rounds", type=int, default=3,
                   help="maximum review/revise rounds (default: %(default)s)")

    e = sub.add_parser("eval", help="evaluate one harness state on dev or holdout")
    e.add_argument("--split", choices=["dev", "holdout"], required=True)
    e.add_argument("--state", type=Path, required=True)
    e.add_argument("--repeats", type=int, default=2)
    e.add_argument("--workers", type=int, default=4)
    e.add_argument("--out", type=Path, default=None,
                   help="output directory (default runs/eval-<tag>)")
    e.add_argument("--tag", default=None, help="tag for the default output directory name")
    e.add_argument("--no-temp-proxy", action="store_true")
    e.add_argument("--model", default=None)
    e.add_argument("--meter", action="store_true", help="print one line per finished task")
    e.add_argument("--timeout", type=int, default=prime_eval.DEFAULT_TIMEOUT_S)

    a = ap.parse_args(argv)
    if a.cmd == "run":
        try:
            run(generations=a.generations, workers=a.workers, repeats=a.repeats,
                model=a.model, out=a.out, state_path=a.state,
                temp_proxy=not a.no_temp_proxy, max_cost_usd=a.max_cost_usd,
                timeout_s=a.timeout, review=a.review, review_rounds=a.review_rounds)
        except (ValueError, RuntimeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        return 0

    if a.cmd == "eval":
        tag = a.tag or time.strftime("%Y%m%d-%H%M%S")
        out = a.out if a.out is not None else DEFAULT_OUT / f"eval-{tag}"
        try:
            summary = prime_eval.evaluate_repeated(
                a.state, a.split, out, repeats=a.repeats, workers=a.workers, model=a.model,
                sandbox="bwrap", temp_proxy=not a.no_temp_proxy, timeout_s=a.timeout,
                meter_out=a.meter)
        except (ValueError, RuntimeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(_compact_eval(summary), indent=1))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
