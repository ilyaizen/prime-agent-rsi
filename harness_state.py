#!/usr/bin/env python3
"""Continual harness state document for a Prime Agent generation.

A generation is one global ``harness_state.json`` file loaded from the agent
dir as ``harness/harness_state.json``. Generation 0 is the baseline: all entry
kinds are empty, so the agent gets no supplemental workflow advice and the
immutable base system prompt is untouched. Evolved generations add prompt,
memory, skill or subagent entries (factory entries stay empty).

The schema mirrors what Prime Agent 0.10.10 loads (crates/pa-core/src/
refinement/mod.rs): top-level ``schema`` (1), ``entries`` keyed by kind then
entry id, and ``refinements``. Each entry requires id, kind, title, content,
path, reference, arguments, metadata, source, created_at, updated_at and
version; ``scope`` is optional. Malformed entries are silently skipped by
Prime Agent, so this module rejects them up front with a clear reason.

Standard library only.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import sys
from pathlib import Path

SCHEMA = 1
KINDS = ("prompt", "memory", "skill", "subagent", "factory")
MAX_ENTRY_WORDS = 200
MAX_TOTAL_WORDS = 400
MAX_ENTRIES_PER_KIND = 5
MAX_ENTRIES_TOTAL = 12

# Exact entry fields per the probe report Q1 (working harness_state.json) plus
# the optional `scope`. Unknown fields are rejected.
REQUIRED_ENTRY_FIELDS = (
    "id", "kind", "title", "content", "path", "reference", "arguments",
    "metadata", "source", "created_at", "updated_at", "version",
)
OPTIONAL_ENTRY_FIELDS = ("scope",)
SCOPES = {"local", "global"}

GEN0_STATE = {
    "schema": 1,
    "entries": {"prompt": {}, "memory": {}, "skill": {}, "subagent": {}, "factory": {}},
    "refinements": [],
}


def gen0_state() -> dict:
    """A fresh copy of the baseline state."""
    return json.loads(json.dumps(GEN0_STATE))


def load_state(path: str | Path) -> dict:
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8"))


def dump_state(path: str | Path, state: dict) -> None:
    """Write the canonical pretty form: indent=1, key order preserved, newline."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(state, indent=1, sort_keys=False) + "\n", encoding="utf-8")


def validate_state(state) -> tuple[bool, str]:
    """Return (ok, reason). Reasons are specific so an RSI gate can log them."""
    if not isinstance(state, dict):
        return False, "state is not a JSON object"
    extra_top = sorted(set(state) - {"schema", "entries", "refinements"})
    if extra_top:
        return False, f"unknown top-level keys: {extra_top}"
    if "schema" not in state:
        return False, "missing top-level key: schema"
    if isinstance(state["schema"], bool) or state["schema"] != SCHEMA:
        return False, f"schema must be {SCHEMA} (got {state['schema']!r})"
    if "entries" not in state:
        return False, "missing top-level key: entries"
    entries = state["entries"]
    if not isinstance(entries, dict):
        return False, "entries must be an object"
    if "refinements" in state and not isinstance(state["refinements"], list):
        return False, "refinements must be a list"
    extra_kinds = sorted(set(entries) - set(KINDS))
    if extra_kinds:
        return False, f"unknown entry kinds: {extra_kinds}"
    if entries.get("factory"):
        return False, "factory entries are not allowed"

    total_entries = 0
    total_words = 0
    for kind in KINDS:
        if kind not in entries:
            continue
        bucket = entries[kind]
        if not isinstance(bucket, dict):
            return False, f"entries[{kind!r}] must be an object of id -> entry"
        if len(bucket) > MAX_ENTRIES_PER_KIND:
            return False, (f"too many {kind} entries: {len(bucket)} "
                           f"(cap {MAX_ENTRIES_PER_KIND})")
        for eid in sorted(bucket):
            e = bucket[eid]
            where = f"{kind}/{eid}"
            if not isinstance(eid, str) or not eid:
                return False, f"{kind}: entry keys must be non-empty strings"
            if not isinstance(e, dict):
                return False, f"entry {where} is not an object"
            missing = [f for f in REQUIRED_ENTRY_FIELDS if f not in e]
            if missing:
                return False, f"entry {where} missing required fields: {missing}"
            extra = sorted(set(e) - set(REQUIRED_ENTRY_FIELDS) - set(OPTIONAL_ENTRY_FIELDS))
            if extra:
                return False, f"entry {where} has unknown fields: {extra}"
            if not isinstance(e["id"], str) or not e["id"]:
                return False, f"entry {where}: id must be a non-empty string"
            if e["id"] != eid:
                return False, f"entry {where}: id {e['id']!r} does not match its key {eid!r}"
            if not isinstance(e["kind"], str) or not e["kind"]:
                return False, f"entry {where}: kind must be a non-empty string"
            if e["kind"] != kind:
                return False, f"entry {where}: kind {e['kind']!r} does not match container {kind!r}"
            if not isinstance(e["title"], str) or not e["title"].strip():
                return False, f"entry {where}: title must be a non-empty string"
            if not isinstance(e["content"], str) or not e["content"].strip():
                return False, f"entry {where}: content must be a non-empty string"
            for f in ("path", "source", "created_at", "updated_at"):
                if not isinstance(e[f], str):
                    return False, f"entry {where}: {f} must be a string"
            for f in ("reference", "arguments", "metadata"):
                if not isinstance(e[f], dict):
                    return False, f"entry {where}: {f} must be an object"
            if "scope" in e and (not isinstance(e["scope"], str) or e["scope"] not in SCOPES):
                return False, f"entry {where}: scope must be one of {sorted(SCOPES)} (got {e['scope']!r})"
            v = e["version"]
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                return False, f"entry {where}: version must be an integer >= 1 (got {v!r})"
            words = len(e["content"].split())
            if words > MAX_ENTRY_WORDS:
                return False, (f"entry {where}: content is {words} words "
                               f"(cap {MAX_ENTRY_WORDS})")
            total_words += words
            total_entries += 1
            if total_entries > MAX_ENTRIES_TOTAL:
                return False, (f"too many entries: {total_entries} "
                               f"(cap {MAX_ENTRIES_TOTAL})")
    if total_words > MAX_TOTAL_WORDS:
        return False, f"total entry content is {total_words} words (cap {MAX_TOTAL_WORDS})"
    return True, "ok"


def canonical_bytes(state: dict) -> bytes:
    """Key-sorted, whitespace-free JSON bytes for semantic comparison."""
    return json.dumps(state, sort_keys=True, separators=(",", ":")).encode("utf-8")


def state_fingerprint(state: dict) -> str:
    """SHA-256 of the canonical bytes; ignores formatting and key order."""
    return hashlib.sha256(canonical_bytes(state)).hexdigest()


def diff_state_text(a: dict, b: dict, fromfile: str = "a/harness_state.json",
                    tofile: str = "b/harness_state.json") -> str:
    """Unified diff of the pretty (sorted-key) JSON forms, for diff-gen-N.patch."""
    la = (json.dumps(a, indent=1, sort_keys=True) + "\n").splitlines(keepends=True)
    lb = (json.dumps(b, indent=1, sort_keys=True) + "\n").splitlines(keepends=True)
    return "".join(difflib.unified_diff(la, lb, fromfile=fromfile, tofile=tofile))


def _main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[1] == "init":
        dump_state(argv[2], GEN0_STATE)
        print(f"wrote {argv[2]}")
        return 0
    if len(argv) == 3 and argv[1] == "validate":
        state = load_state(argv[2])
        ok, reason = validate_state(state)
        print(f"{'valid' if ok else 'invalid'}: {reason}")
        return 0 if ok else 1
    if len(argv) == 3 and argv[1] == "fingerprint":
        print(state_fingerprint(load_state(argv[2])))
        return 0
    print("usage: harness_state.py init|validate|fingerprint <path>", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(_main(sys.argv))
