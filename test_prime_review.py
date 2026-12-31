#!/usr/bin/env python3
"""Offline review contract tests; never use the project's approved/ or runs/."""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import harness_state
import prime_review as review
import rsi

HERE = Path(__file__).resolve().parent
TOKEN = "DUMMY-NOUS-TOKEN"


def candidate():
    state = harness_state.gen0_state()
    state["entries"]["memory"]["m"] = {
        "id": "m", "kind": "memory", "title": "Keep $brief {literal} café 🐟",
        "content": 'Original ${state_json} {"brace": "\\path"}\nNext line', "path": "general",
        "reference": {"keys": ["x", "y"]}, "arguments": {}, "metadata": {"price": "$5"},
        "source": "test", "created_at": "", "updated_at": "", "version": 1,
    }
    return state


class TestParsing(unittest.TestCase):
    def test_strict_verdict(self):
        self.assertEqual(review.parse_reviewer_output(' \n{"verdict":"approve","findings":[]} '), ("approve", []))
        self.assertEqual(review.parse_reviewer_output('{"verdict":"reject","findings":["fix $x"]}'), ("reject", ["fix $x"]))
        for text in (
            '{"verdict":"approve","findings":[],"extra":1}',
            '{"verdict":"approve","findings":["issue"]}',
            '{"verdict":"reject","findings":[]}',
            '{"verdict":"approve","findings":[{}]}',
            '{"verdict":"reject","findings":[" "]}',
            '{"verdict":"approve"}',
            '{"verdict":"reject","verdict":"approve","findings":[]}',
            'prefix {"verdict":"approve","findings":[]}',
            '{"verdict":"approve","findings":[]} {}', '[]', 'null',
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                review.parse_reviewer_output(text)

    def test_nested_strict_state(self):
        state = json.dumps(candidate())
        self.assertEqual(review.parse_state(state), candidate())
        for text in (state.replace('"price":', '"price": 0, "price":'),
                     state.replace('"$5"', 'NaN'), state.replace('"$5"', '1e999'),
                     state.replace('"$5"', '-Infinity'), state.replace('"schema": 1', '"schema": 2'),
                     state.replace('"schema": 1', '"schema": 1.0'),
                     f"```json\n{state}\n```", "null"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                review.parse_state(text)

    def test_template_nonrecursive_substitution(self):
        state = json.dumps(candidate(), ensure_ascii=False, indent=3)
        brief = '$state_json ${findings} {"literal": "\\t"} €'
        findings = ['Fix ${brief} {x} "quote" \\']
        reviewer = review.build_reviewer_brief(brief, state)
        reviser = review.build_reviser_brief(brief, state, findings)
        self.assertIn(brief, reviewer)
        self.assertIn(brief, reviser)
        self.assertIn(json.dumps(findings), reviser)
        for prompt in (reviewer, reviser):
            self.assertTrue(prompt.endswith(state))
            self.assertEqual(json.loads(prompt.split("harness_state.json:\n")[-1]), candidate())


class TestRouteLedger(unittest.TestCase):
    def test_installed_add_api_with_temporary_hermes_home(self):
        installed = review.hermes_home() / review.ROUTE_LEDGER_SCRIPT
        if not installed.is_file():
            self.skipTest("advanced-delegation route ledger not installed")
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            script = home / review.ROUTE_LEDGER_SCRIPT
            script.parent.mkdir(parents=True)
            shutil.copyfile(installed, script)
            data = home / "plugin-data/advanced-delegation"
            data.mkdir(parents=True)
            (data / "routes.json").write_text(json.dumps({"routes": [
                {"where": review.GOLDFISH[0], "model": review.GOLDFISH[1],
                 "name": "goldfish", "fingerprint": "synthetic-fingerprint"}]}))
            with patch.dict(os.environ, {"HERMES_HOME": str(home)}):
                record = review.route_recorder()
                self.assertIsNotNone(record)
                self.assertEqual(record(review.Attempt("reviewer", *review.GOLDFISH, 1, 1, False,
                    review.Usage(), verdict="reject")), "recorded")
                self.assertEqual(record(review.Attempt("reviewer", *review.GOLDFISH, 1, 2, False,
                    review.Usage(), verdict="timeout", error="attempt-timeout")), "recorded")
                self.assertEqual(record(review.Attempt("reviser", *review.ELEPHANT, 1, 1, False,
                    review.Usage(), verdict="revised")), "unmapped")
            rows = [json.loads(line) for line in (data / "routing-ledger.jsonl").read_text().splitlines()]
            self.assertEqual([(r['route'], r['outcome'], r['cause'], r['evidence']) for r in rows], [
                ("goldfish", "pass", "", "reject"), ("goldfish", "fail", "env", "timeout:attempt-timeout")])


class Offline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="test-prime-review-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.launcher = self.root / "fake-launcher"
        shutil.copyfile(HERE / "offline_review_launcher.py", self.launcher)
        self.launcher.chmod(0o700)
        self.candidate, self.brief = self.root / "candidate.json", self.root / "brief.txt"
        self.approved = self.root / "approved.json"
        self.ledger, self.metrics = self.root / "attempts.jsonl", self.root / "metrics.json"
        self.original = ("\r\n " + json.dumps(candidate(), ensure_ascii=False, indent=3) + "\r\n").encode()
        self.candidate.write_bytes(self.original)
        self.env = {**os.environ, "PRIME_REVIEW_LAUNCHER": str(self.launcher), "HERMES_HOME": str(self.root),
                    "OPENROUTER_API_KEY": "MUST-NOT-LEAK"}

    def cli(self, case, *flags, preexisting=False):
        if not preexisting:
            for p in (self.approved, self.ledger, self.metrics):
                p.unlink(missing_ok=True)
        self.brief.write_text(f'CASE: {case}\nPreserve $state_json, $5, {{braces}}, "quotes", backslash \\ and café.\n')
        return subprocess.run([sys.executable, str(HERE / "prime_review.py"), "--candidate", str(self.candidate),
            "--brief", str(self.brief), "--approved-output", str(self.approved), "--ledger", str(self.ledger),
            "--output-metrics", str(self.metrics), "--max-retries", "0", "--attempt-timeout", "4", *flags],
            env=self.env, cwd=self.root, capture_output=True, text=True, timeout=15)

    def attempts(self, proc):
        rows = [json.loads(line) for line in self.ledger.read_text().splitlines()]
        self.assertEqual(rows, [json.loads(line) for line in proc.stdout.splitlines()])
        self.assertEqual(rows, json.loads(self.metrics.read_text())["attempts"])
        self.assertNotIn("PRIVATE-REASONING", self.metrics.read_text())
        self.assertNotIn("Fix $findings", self.metrics.read_text())
        self.assertFalse((self.root / "plugin-data").exists())
        return rows

    def test_cli_elephant_reject_revise_approve_preserves_json(self):
        p = self.cli("reject", "--model", "elephant", "--allow-nonfree")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        rows = self.attempts(p)
        self.assertEqual([(r["role"], r["provider"], r["model"], r["verdict"]) for r in rows], [
            ("reviewer", *review.GOLDFISH, "reject"), ("reviser", *review.ELEPHANT, "revised"),
            ("reviewer", *review.GOLDFISH, "approve")])
        self.assertEqual(self.candidate.read_bytes(), self.original)
        revised = candidate()
        revised["entries"]["memory"]["m"]["content"] = 'Revised café 🐘 {"literal": "$state_json"} \\newline\nNext line'
        expected = (" \n" + json.dumps(revised, ensure_ascii=False, indent=2).replace("\n", "\r\n") + "\n ").encode()
        self.assertEqual(self.approved.read_bytes(), expected)
        for r in rows:
            self.assertEqual((r['responses'], r['tokens_input'], r['tokens_output'], r['tokens_cache_read'],
                              r['tokens_cache_write'], r['tokens_total']), (2, 20, 12, 6, 2, 40))
            self.assertAlmostEqual(r['output_tokens_per_sec'], 12 / r['duration_sec'])
        report = json.loads(self.metrics.read_text())
        self.assertEqual(report["total_tokens"], 120)
        self.assertAlmostEqual(report["total_cost_usd"], .06)

    def test_cli_standalone_defaults_to_free_and_requires_paid_opt_in(self):
        p = self.cli("free_default")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertEqual([r["provider"] for r in self.attempts(p)], ["openrouter"] * 3)
        p = self.cli("approve", "--model", "elephant")
        self.assertEqual(p.returncode, 2)
        self.assertIn("--allow-nonfree", p.stderr)
        self.assertFalse(self.ledger.exists())

    def test_approve_preserves_input_bytes_and_never_overwrites(self):
        p = self.cli("decoy")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertEqual(self.approved.read_bytes(), self.original)
        self.assertEqual(len(self.attempts(p)), 1)
        p = self.cli("approve", preexisting=True)
        self.assertEqual(p.returncode, 2)
        self.assertEqual(self.approved.read_bytes(), self.original)
        self.assertEqual(p.stdout, "")

    def test_cli_fail_closed(self):
        for case, verdict, error in (
            ("nonzero", "error", "nonzero-exit"),
            ("wrong_pid", "error", "missing-or-mismatched-run"),
            ("stale", "error", "missing-or-mismatched-run"),
            ("wrong_watch_exit", "error", "missing-or-mismatched-run"),
            ("invalid_json", "invalid_output", "invalid-verdict-or-state"),
            ("duplicate_json", "invalid_output", "invalid-verdict-or-state"),
            ("bad_deltas", "invalid_output", "invalid-answer-stream"),
            ("mismatched_output", "invalid_output", "invalid-answer-stream"),
        ):
            with self.subTest(case=case):
                flags = () if verdict == "invalid_output" else ("--no-nvidia-fallback",)
                p = self.cli(case, *flags)
                self.assertEqual(p.returncode, 2, p.stderr + p.stdout)
                self.assertFalse(self.approved.exists())
                self.assertEqual([(r['verdict'], r['error']) for r in self.attempts(p)], [(verdict, error)])

    def test_timeout_kills_child_and_grandchild_sessions(self):
        start = time.monotonic()
        p = self.cli("timeout", "--attempt-timeout", "1", "--no-nvidia-fallback")
        self.assertEqual(p.returncode, 2, p.stderr + p.stdout)
        self.assertLess(time.monotonic() - start, 5)
        self.assertFalse(self.approved.exists())
        self.assertEqual([(r['verdict'], r['exit_code'], r['tokens_total']) for r in self.attempts(p)], [("timeout", 124, 40)])
        for path in Path("/proc").glob("[0-9]*/cmdline"):
            try:
                args = path.read_bytes().split(b"\0")
            except OSError:
                continue
            self.assertNotIn(b"prime-review-escaped-child", args)
            self.assertNotIn(b"prime-review-escaped-grandchild", args)

    def test_fallback_is_bounded_on_both_roles(self):
        p = self.cli("fallback", "--max-retries", "2")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        rows = self.attempts(p)
        self.assertEqual([(r['provider'], r['verdict'], r['fallback'], r['attempt']) for r in rows], [
            ("openrouter", "error", False, 1), ("openrouter", "error", False, 2),
            ("openrouter", "error", False, 3), ("nvidia", "approve", True, 4)])
        p = self.cli("reviser_fallback", "--model", "elephant", "--allow-nonfree")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertEqual([(r['role'], r['provider'], r['verdict']) for r in self.attempts(p)], [
            ("reviewer", "openrouter", "reject"), ("reviser", "nous", "error"),
            ("reviser", "nvidia", "revised"), ("reviewer", "openrouter", "approve")])
        p = self.cli("timeout_fallback", "--attempt-timeout", "1")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertEqual([r['verdict'] for r in self.attempts(p)], ["timeout", "approve"])

    def test_no_revision_after_last_rejection(self):
        p = self.cli("reject", "--rounds", "1", "--model", "elephant", "--allow-nonfree")
        self.assertEqual(p.returncode, 1, p.stderr + p.stdout)
        self.assertFalse(self.approved.exists())
        self.assertEqual([(r['role'], r['verdict']) for r in self.attempts(p)], [("reviewer", "reject")])

    def test_missing_cost_is_not_zero_and_preserves_known_subtotal(self):
        p = self.cli("missing_cost", "--model", "elephant", "--allow-nonfree")
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertEqual([r['cost_usd'] for r in self.attempts(p)], [None, None, None])
        report = json.loads(self.metrics.read_text())
        self.assertIsNone(report['total_cost_usd'])
        self.assertAlmostEqual(report['known_cost_usd'], .03)

    def rsi_cli(self, case, *, enable=True, budget=5, gate=80, rounds=3):
        baseline = self.root / "baseline.json"
        harness_state.dump_state(baseline, harness_state.gen0_state())
        out = self.root / "rsi-output"
        evaluations = []

        def evaluate(state_path, split, output, *, workers, **_):
            state = harness_state.load_state(state_path)
            is_candidate = bool(state["entries"]["memory"])
            evaluations.append((split, workers, state, Path(output).name))
            return {"score": 1.0, "scores": [1.0], "passed": 1, "total": 1,
                    "tokens": gate if is_candidate else 100, "token_totals": [100],
                    "cost_usd": .01, "tasks": [], "repeats": 1}

        def edit(meta_dir, *_args, **_kwargs):
            (meta_dir / "current/harness_state.json").write_bytes(self.original)
            (meta_dir / "PRIVATE-HOLDOUT-FIXTURE").touch()
            (meta_dir / "transcripts/dev.json").write_text("PRIVATE-DEV-TRANSCRIPT")
            return {"candidate_present": True, "cost_usd": .02, "total_tokens": 13}

        real = rsi._review_brief
        argv = ["run", "--state", str(baseline), "--out", str(out), "--generations", "1", "--workers", "12",
                "--repeats", "1", "--timeout", "4", "--max-cost-usd", str(budget)]
        if enable:
            argv += ["--review", "--review-rounds", str(rounds)]
        output = io.StringIO()
        with (patch.dict(os.environ, self.env), patch.object(rsi.prime_eval, "BWRAP", "present"),
              patch.object(rsi.prime_eval, "read_nous_auth", return_value={"access_token": TOKEN, "base_url": "offline"}),
              patch.object(rsi.prime_eval, "pricing", return_value={}),
              patch.object(rsi.prime_eval, "evaluate_repeated", side_effect=evaluate),
              patch.object(rsi, "run_meta_agent", side_effect=edit),
              patch.object(rsi, "_review_brief", side_effect=lambda *a: f"CASE: {case}\n" + real(*a)),
              patch.object(review, "route_recorder", side_effect=AssertionError("must not write global ledger")),
              redirect_stdout(output)):
            self.assertEqual(rsi.main(argv), 0)
        run = next(out.glob("rsi-*"))
        return run, json.loads((run / "summary.json").read_text()), evaluations

    def test_rsi_cli_elephant_workers_and_gate(self):
        run, summary, evaluations = self.rsi_cli("reject", gate=98)
        self.assertEqual([e[:2] for e in evaluations], [("dev", 4), ("dev", 4), ("holdout", 4)])
        self.assertTrue(evaluations[1][2]["entries"]["memory"]["m"]["content"].startswith("Revised"))
        self.assertEqual(summary['history'][-1]['status'], 'rejected-no-gain')
        self.assertEqual(summary['best_gen'], 0)
        self.assertAlmostEqual(summary['cost_totals']['review_cost_usd'], .06)
        self.assertAlmostEqual(summary['cost_totals']['total_cost_usd'], .11)
        self.assertEqual(summary['cost_totals']['review_tokens'], 120)
        local = next(run.glob("review-gen-1-*"))
        self.assertEqual((local / "approved.json").read_bytes(), (run / "gens/gen-1/harness_state.json").read_bytes())
        self.assertIn("Revised", (run / "diff-gen-1.patch").read_text())
        self.assertIn("| candidate review | 120 | $0.060000 |", (run / "report.md").read_text())

    def test_rsi_rejects_approved_noop_before_dev(self):
        run, summary, evaluations = self.rsi_cli("noop")
        self.assertEqual(summary['history'][-1]['status'], 'rejected-noop')
        self.assertEqual([e[0] for e in evaluations], ["dev", "holdout"])
        self.assertEqual((run / "gens/gen-1/harness_state.json").read_bytes(), self.original)
        self.assertFalse((run / "diff-gen-1.patch").exists())

    def test_rsi_cap_includes_failed_paid_attempt_before_retry(self):
        run, summary, evaluations = self.rsi_cli("paid_retry", budget=.08)
        self.assertTrue(summary['budget_cap_hit'])
        self.assertEqual(summary['history'][-1]['status'], 'budget-cap')
        self.assertEqual([e[0] for e in evaluations], ["dev"])
        self.assertAlmostEqual(summary['cost_totals']['review_cost_usd'], .06)
        local = next(run.glob("review-gen-1-*"))
        rows = [json.loads(line) for line in (local / "attempts.jsonl").read_text().splitlines()]
        self.assertEqual([r['verdict'] for r in rows], ["reject", "error"])
        self.assertFalse((local / "approved.json").exists())

    def test_rsi_review_approval_still_requires_and_can_pass_gate(self):
        _, summary, evaluations = self.rsi_cli("reject", gate=95)
        self.assertEqual(summary['best_gen'], 1)
        self.assertEqual(summary['history'][-1]['status'], 'accepted')
        self.assertEqual([e[0] for e in evaluations], ["dev", "dev", "holdout", "holdout"])

    def test_rsi_review_disabled_keeps_worker_count_and_candidate(self):
        run, summary, evaluations = self.rsi_cli("approve", enable=False)
        self.assertEqual(summary['best_gen'], 1)
        self.assertEqual({e[1] for e in evaluations}, {12})
        self.assertEqual(evaluations[1][2], candidate())
        self.assertFalse(list(run.glob("review-gen-*")))
        self.assertNotIn('review_cost_usd', summary['cost_totals'])

    def test_rsi_reject_and_error_skip_candidate_dev(self):
        for case, status in (("reject", "rejected-review"), ("nonzero", "review-error")):
            with self.subTest(case=case):
                run, summary, evaluations = self.rsi_cli(case, rounds=1)
                self.assertEqual(summary['history'][-1]['status'], status)
                self.assertEqual([e[0] for e in evaluations], ["dev", "holdout"])
                self.assertFalse(list(run.glob("review-gen-*/approved.json")))
                shutil.rmtree(run.parent)


if __name__ == "__main__":
    unittest.main()
