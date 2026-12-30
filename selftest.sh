#!/usr/bin/env bash
# selftest: every task checker rejects the empty state and accepts its reference solution.
set -euo pipefail
cd "$(dirname "$0")"
python3 selftest.py
