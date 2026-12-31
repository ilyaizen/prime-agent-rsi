#!/usr/bin/env python3
"""Test-only hermes-prime fixture. Tests copy it to a temporary executable."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cwd", type=Path)
    parser.add_argument("brief", type=Path)
    parser.add_argument("--provider")
    parser.add_argument("--model")
    parser.add_argument("--timeout")
    args = parser.parse_args()
    state_bytes = (args.cwd / "current/harness_state.json").read_bytes()
    state = json.loads(state_bytes)
    brief = args.brief.read_bytes().decode("utf-8")
    reviser = brief.startswith("You are a reviser")
    marker = "Rejected candidate" if reviser else "Candidate"
    _, separator, supplied = brief.rpartition(f"{marker} harness_state.json:\n")
    assert separator and supplied.encode("utf-8") == state_bytes
    assert list(args.cwd.iterdir()) == [args.cwd / "current"]
    assert Path.cwd() == args.cwd
    assert not Path("/home").exists()
    assert not (args.cwd / "runs").exists()
    assert "PRIVATE-HOLDOUT-FIXTURE" not in brief
    assert "PRIVATE-DEV-TRANSCRIPT" not in brief
    assert "DUMMY-NOUS-TOKEN" not in brief
    assert "OPENROUTER_API_KEY" not in os.environ
    (args.cwd / "only-this-attempt").touch()
    case = re.findall(r"^CASE: ([a-z_]+)$", brief, flags=re.M)[0]
    contents = [e["content"] for e in state["entries"]["memory"].values()]
    final = any(c.startswith("Revised") for c in contents)
    revised = dict(state)
    if contents:
        revised["entries"]["memory"]["m"]["content"] = 'Revised café 🐘 {"literal": "$state_json"} \\newline\nNext line'
    else:
        revised["refinements"] = ["Revised {braces} ${brief} 🐘"]
    findings = ["Fix $findings and ${brief}, preserve {braces}, quote \" and \\."]
    if reviser:
        assert json.loads(brief.split("Findings (JSON):\n", 1)[1].split("\n\nOriginal brief:", 1)[0]) == findings
        if case == "noop":
            revised = {"schema": 1, "entries": {k: {} for k in ("prompt", "memory", "skill", "subagent", "factory")}, "refinements": []}
        elif case != "free_default":
            if case == "reviser_fallback" and args.provider != "nvidia":
                assert args.provider == "nous"
            elif case == "reviser_fallback":
                assert args.model == "nvidia/nemotron-3.5-super-vl-120b-a12b"
            else:
                assert args.provider == "nous" and args.model == "deepseek/deepseek-v4.1-flash-1214"
        else:
            assert args.provider == "openrouter"
        text = " \n" + json.dumps(revised, ensure_ascii=False, indent=2).replace("\n", "\r\n") + "\n "
    else:
        reject = case in {"reject", "missing_cost", "noop", "reviser_fallback", "paid_retry", "free_default"} and not final
        if case == "noop":
            reject = bool(contents)
        text = json.dumps({"verdict": "reject" if reject else "approve", "findings": findings if reject else []})
        if case == "invalid_json":
            text = f"```json\n{text}\n```"
        elif case == "duplicate_json":
            text = '{"verdict":"reject","verdict":"approve","findings":[]}'
    started = time.time()
    pid = os.getpid()
    root = Path.home() / ".local/state/hermes-prime/runs"
    run = root / f"attempt-{pid}"
    (run / "sessions").mkdir(parents=True)
    info = dict(pid=pid, repo=args.cwd.name, model=args.model, start=started, exit=None, tokens=9_999_999)
    if case == "wrong_pid":
        info["pid"] += 1
    if case == "stale":
        info["start"] -= 3600
    (run / "watch.json").write_text(json.dumps(info))
    event = lambda delta: {"type": "text_delta", "delta": delta}
    split = len(text) // 2
    lines = [json.dumps(event(s)) for s in (text[:split], text[split:])]
    if case == "bad_deltas":
        lines.insert(1, "!BROKEN!")
    (run / "text_deltas.jsonl").write_text("\n".join(lines) + "\n")
    cost = .03 if args.provider == "nous" else 0
    message = lambda rid, cost: {"type": "message", "message": {"role": "assistant", "responseId": rid,
        "usage": {"input": 10, "output": 6, "cacheRead": 3, "cacheWrite": 1, "totalTokens": 20,
                  "cost": {"total": cost}}, "content": [{"type": "thinking", "thinking": "PRIVATE-REASONING"}]}}
    user = {"type": "message", "message": {"role": "user", "usage": {"input": 1000000}}}
    (run / "sessions/a.jsonl").write_text("\n".join(map(json.dumps, [message("r1", cost), user])) + "\n")
    (run / "sessions/b.jsonl").write_text("\n".join(map(json.dumps, [message("r1", cost), message("r2", None if case == "missing_cost" else cost)])) + "\n")
    if case in {"timeout", "timeout_fallback"} and args.provider != "nvidia":
        # Both nested children leave their parent's process group. A pipe-only
        # wait or killpg(launcher) without a PID namespace must not pass.
        subprocess.Popen([sys.executable, "-c", "import subprocess,sys,time; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)', 'prime-review-escaped-grandchild'], start_new_session=True); time.sleep(30)", "prime-review-escaped-child"], start_new_session=True)
        sys.stdout.buffer.write((text + "\n").encode())
        sys.stdout.flush()
        time.sleep(30)
    code = 0
    if case == "nonzero" or (case == "fallback" and args.provider != "nvidia"):
        code = 7
    if case in {"reviser_fallback", "paid_retry"} and reviser and args.provider == "nous":
        code = 7
    if case == "wrong_watch_exit":
        info["exit"] = 8
    else:
        info["exit"] = code
    info["end"] = time.time()
    (run / "watch.json").write_text(json.dumps(info))
    if case in {"stale", "wrong_pid", "decoy"}:
        decoy = root / "zz-latest"
        decoy.mkdir()
        wrong = dict(info, pid=pid, repo="not-our-cwd", start=time.time())
        (decoy / "watch.json").write_text(json.dumps(wrong))
        (decoy / "text_deltas.jsonl").write_text(json.dumps(event(text)) + "\n")
    if case == "mismatched_output":
        text = text + " extra"
    sys.stdout.buffer.write((text + "\n").encode())
    return code


if __name__ == "__main__":
    sys.exit(main())
