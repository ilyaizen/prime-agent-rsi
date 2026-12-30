#!/usr/bin/env python3
"""Sanity check for the task suite: every task's checker rejects the empty
state and accepts its reference solution."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import tasks


def check_one(task: tasks.Task) -> tuple[str, bool, str]:
    root = Path(tempfile.mkdtemp(prefix=f"selftest-{task.id}-"))
    try:
        t0 = root / "empty"
        t0.mkdir()
        task.setup(t0)
        ok_empty, detail = task.check(t0)
        if ok_empty:
            return task.id, False, "checker accepts the unsolved sandbox"

        t1 = root / "solved"
        t1.mkdir()
        task.setup(t1)
        r = subprocess.run(["bash", "-c", task.solution], cwd=t1, capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            return task.id, False, f"solution exited {r.returncode}: {r.stderr.strip()[-300:]}"
        ok, detail = task.check(t1)
        return task.id, ok, "ok" if ok else f"solution rejected: {detail}"
    finally:
        shutil.rmtree(root, ignore_errors=True)


def main() -> int:
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(check_one, tasks.ALL))
    bad = [(tid, msg) for tid, ok, msg in results if not ok]
    for tid, ok, msg in results:
        print(f"{'PASS' if ok else 'FAIL'} {tid}: {msg}")
    print(f"\n{len(results) - len(bad)}/{len(results)} tasks valid")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
