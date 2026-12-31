# prime-agent-rsi

Brute RSI on the Prime Agent (0.10.10) global Continual Harness state: can the model make headless shell-agent runs cheaper by editing the small global `harness_state.json` it receives as a digest on every session, keeping only edits that pass a fixed dev gate? This is a narrow harness-level experiment, not a claim about autonomous model self-improvement.

## Mutable surface

`gens/gen-0/harness_state.json` is the baseline: schema 1, every entry kind empty, so the agent receives no supplemental advice and the immutable base system prompt is untouched. Evolved generations may add global entries of kind `prompt`, `memory`, `skill` or `subagent` (`factory` stays empty). Each entry follows the Prime Agent entry schema (`id`, `kind`, `title`, `content`, `path`, `scope`, `reference`, `arguments`, `metadata`, `source`, `created_at`, `updated_at`, `version`).

Verified behavior (probe Q1): on every headless session the global entries are merged into a `harness_digest` message rendered as `- [global:<id>] <title> (<path>, v<version>): <content>`. Content is truncated at 140 characters and only the top 3 entries per kind appear. Every word is re-sent every turn of every task. `harness_state.validate_state` enforces exact entry fields, allowed kinds, empty `factory`, at most 200 words per entry, 400 words total, 5 entries per kind and 12 entries total. Tasks, checkers, evaluator code and the base system prompt are outside the surface.

## Isolation

Every Prime Agent run (dev, holdout and the meta editor) executes inside Bubblewrap with the probe-verified template: read-only `/usr`, derived `/bin /lib /lib64 /sbin` symlinks, read-only `/etc`, `/run/systemd/resolve` read-only (DNS; `/etc/resolv.conf` points into it), `/dev`, `/proc`, tmpfs `/tmp`, read-only binds for the Prime Agent install and kernel venv, a private writable `/work/task` and `/work/home/.prime/agent`, the host home otherwise hidden (no `~/.hermes`, no project repos), `--clearenv`, shared network for the provider API. The Nous token is derived at runtime from `~/.hermes/auth.json` (`providers.nous.access_token`) and passed only through the child environment; it is never written to disk or printed, and this project never calls the OAuth refresh endpoint. Prime Agent 0.10.10 has no temperature setting; by default `models.json` points at a loopback proxy that injects `temperature: 0` (`--no-temp-proxy` skips it).

## Gate

`rsi.py` evaluates gen-0 on the 16-task dev suite with `--repeats` passes (default 2, fresh sandboxes, median total tokens, mean pass rate). Each generation, Prime Agent runs as a meta-agent on a copy of the incumbent `harness_state.json` plus a dev report and session transcripts for the three most token-expensive dev tasks. A candidate is rejected before evaluation if it is missing, unparseable or schema-invalid (`rejected-invalid`), or semantically identical to the incumbent (`rejected-noop`, canonical fingerprint). Otherwise `diff-gen-g.patch` is written and the dev suite is re-run; the candidate is kept only if mean pass rate rises or ties with at least 5% fewer median total tokens (prompt + completion). Holdout (15 tasks) is never shown to the editor and is evaluated at the end on the best generation and on gen-0.

## Reproduce

Requirements: Linux with `bwrap`, Python 3 (stdlib only), Prime Agent 0.10.10 at `~/.local/bin/prime-agent`, Hermes Nous auth in `~/.hermes/auth.json`. Model default: `deepseek/deepseek-v4.1-flash-1214`.

```bash
python3 selftest.py
python3 prime_eval.py eval --split dev --state gens/gen-0/harness_state.json \
    --repeats 1 --workers 1 --out runs/eval-pilot --limit-task d06_sum_squares_script --meter
python3 rsi.py run --generations 3 --workers 4 --repeats 2 --max-cost-usd 5.0
```

Single-state evaluation on either split (prints a compact summary JSON and writes `summary.json`):

```bash
python3 rsi.py eval --split dev --state gens/gen-0/harness_state.json --repeats 2 --workers 4 --tag gen0-dev
```

`run` writes `runs/rsi-<stamp>/` with `history.json`, `summary.json`, `report.md`, `diff-gen-*.patch`, per-generation `gens/gen-g/harness_state.json`, meta workspaces `meta-g/` and evaluation sandboxes. `--max-cost-usd` (default 5.0) stops before starting a new generation or holdout evaluation once the cumulative computed provider cost reaches the cap and records status `budget-cap`.

## Optional candidate review

```bash
# RSI: opting into review also authorizes the paid Nous reviser.
python3 rsi.py run --review --review-rounds 3 --workers 4 --max-cost-usd 5.0

# Standalone: Goldfish for both review and revision (free default).
python3 prime_review.py --candidate path/to/harness_state.json --brief brief.txt

# Standalone: opt into the paid Elephant reviser and use explicit new output paths.
python3 prime_review.py --candidate path/to/harness_state.json --brief brief.txt \
  --model elephant --allow-nonfree --approved-output /existing/output/review-123.json \
  --ledger /existing/output/review-123.jsonl --output-metrics /existing/output/review-123.metrics.json
```

RSI uses Goldfish (`openrouter:nvidia/nemotron-3-ultra-550b-a55b:free`) first. On a valid rejection, Nous DeepSeek `deepseek/deepseek-v4.1-flash-1214` can revise, then a fresh Goldfish attempt reviews the revision. On infrastructure failure, each step gets two primary retries and at most one NVIDIA `nvidia/nemotron-3.5-super-vl-120b-a12b` fallback. Invalid model JSON is never accepted and is not itself a reason to switch providers. The last round is review-only. RSI caps eval workers at four while review is enabled and does not change the dev acceptance gate. An approved revision is validated and compared to the incumbent again before dev. Without `--review`, no review runs and the worker setting is unchanged.

Review requires Linux Bubblewrap with user and PID namespaces and the installed `~/.local/bin/hermes-prime`. Each attempt gets a disposable home, session data and workspace; only the brief and candidate are supplied, not the repo, transcript files or holdout. For OpenRouter use Prime Agent's auth file or `OPENROUTER_API_KEY`. Nous requires the existing Hermes proxy listening on loopback port 8645 and its `proxy_token`; NVIDIA fallback requires `NVIDIA_API_KEY` in the invocation environment and the launcher also needs that proxy/token. Live review shares the host network for these routes. The installed launcher sets its own reasoning options. RSI caps review attempts at `min(--timeout, 300)` seconds; standalone defaults to 600 seconds and supports `--max-retries`, `--attempt-timeout`, and `--no-nvidia-fallback`.

With review enabled, RSI uses a unique `runs/rsi-<stamp>-<suffix>/` directory. Each review writes `review-gen-N-*/attempts.jsonl` and `summary.json` in that run; it writes `approved.json` only on approval. Standalone defaults to a new `approved/review-*/` directory and emits attempt JSONL on stdout; exit status is 0 for approved, 1 for final rejection, and 2 for error. Supplied output files must not already exist. Attempt metrics use the matched run's `sessions/*.jsonl`: assistant usage is counted once per `responseId`, with separate input, output, cache read/write, and wall-clock output tokens/sec. A missing cost is unknown (`null`); the subtotal of reported amounts still counts towards the RSI budget, including failed attempts. The cap is checked before starting each next attempt or phase, not an in-flight spend guarantee. Optional real RSI routing records use the installed `route_ledger.py add` for a synced provider/model match and carry only route/role/outcome metadata, never findings, prompts, or state. Standalone and offline fake-launcher tests do not write the shared ledger.

Run offline checks with `python3 -m unittest discover -v` and `python3 selftest.py`. The CLI tests use a network-disabled fake launcher and temporary outputs; RSI CLI tests replace only the editor/evaluation API calls with local fixtures.

## Results: `runs/rsi-20261230-090933`

Completed 2026-12-30 with `python3 rsi.py run --generations 3 --workers 4 --repeats 2 --max-cost-usd 5.0`, model `deepseek/deepseek-v4.1-flash-1214`, budget cap not hit. Costs are computed at Nous list prices, not a bill. Each row is two fresh passes; tokens are prompt + completion including cached prompt tokens.

| Dev generation | Decision vs incumbent | Passes | Tokens by pass -> median | Cost/pass | Editor tokens |
| --- | --- | --- | ---: | ---: | ---: |
| gen-0 | Baseline | 16/16, 16/16 | 692,621 / 696,826 -> 694,723 | $0.014113 | - |
| gen-1 | Accepted, -23.4% | 16/16, 16/16 | 520,223 / 543,724 -> 531,973 | $0.012459 | 111,624 |
| gen-2 | Accepted, -9.4% | 16/16, 16/16 | 482,118 / 482,314 -> 482,216 | $0.011556 | 137,271 |
| gen-3 | Accepted, -9.3% | 16/16, 16/16 | 443,685 / 430,954 -> 437,319 | $0.010698 | 81,125 |

Gen-1 added two prompt notes (use few `python_repl` cells, verify inline and clean scratch files). Gen-2 added a short-output note and compressed both notes. Gen-3 strengthened the one-cell workflow note, added BOM/CRLF defensive reading, and told the agent to stop after one inline verification. The final dev median was **37.0% lower** than baseline at the same 16/16 score.

| Holdout harness | Passes (mean pass rate) | Tokens by pass -> median | Cost/pass |
| --- | --- | ---: | ---: |
| gen-0 baseline | 15/15, 15/15 (100%) | 622,675 / 587,433 -> 605,054 | $0.012731 |
| gen-3 best | 15/15, 15/15 (100%) | 430,408 / 419,343 -> 424,875 | $0.010216 |

Holdout median used **29.8% fewer tokens**; holdout was not shown to the editor and did not decide acceptance.

The three editor runs used 330,020 tokens ($0.010151, 71.3 s). Dev evaluations used 4,292,465 tokens ($0.097652) and holdout evaluations 2,059,859 tokens ($0.045894), for **6,682,344 tokens ($0.153697)** total. A one-repeat pilot before the run scored 16/16 at 707,114 tokens ($0.014563, 62.2 s). Sources: `report.md`, `summary.json`, `history.json`, `diff-gen-*.patch` under the run directory.

This is one run on one model configuration with a saturated dev score. Prompt entries changed together across generations, so the run does not isolate causes, establish a general accuracy gain, or demonstrate model self-improvement. See [design and limitations](docs_internal/design.md).

## Limitations

- Prime Agent 0.10.10 exposes no temperature control; the loopback proxy injects `temperature: 0` by default (`--no-temp-proxy` leaves the provider default). Reruns still differ even at temperature 0.
- Digest truncation is 140 characters and the top 3 entries per kind, so longer instructions never reach the model.
- Prime Agent is not sandboxed by itself; the evaluator wraps it with bwrap. The sandbox isolates the agent process, not the provider client or host, and the token is visible in bwrap's argv while launching.
- Costs are computed from Nous list prices (`<base>/models`) and are not a bill; cached prompt tokens are billed at the cached price.
- Two passes on 16 dev tasks with a saturated dev score measure token efficiency under one model and one prompt surface, not capability gains. The editor sees dev tasks; holdout checks transfer only within this suite.
