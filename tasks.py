#!/usr/bin/env python3
"""Deterministic shell-agent task suite: 16 dev tasks + 15 holdout tasks.

Each task has:
  prompt   the exact user message handed to the harness
  setup    writes the task's input files into a fresh sandbox directory
  check    reads the sandbox and returns (passed, detail); expected values are
           recomputed from the same deterministic generators, never from files
           the agent could have edited
  solution a reference bash solution used only by selftest.py

Several tasks carry real-world traps (BOM + CRLF + parenthesised negatives,
mixed encodings, timezone offsets, scratch-file hygiene) so that the baseline
harness has measurable headroom. Checkers ignore transcript.json, the harness's
own memory file.
"""
from __future__ import annotations

import collections
import csv
import datetime as dt
import io
import json
import random
import re
import sqlite3
import struct
import subprocess
import tarfile
import textwrap
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Callable
from zoneinfo import ZoneInfo


@dataclass
class Task:
    id: str
    split: str
    prompt: str
    setup: Callable[[Path], None]
    check: Callable[[Path], tuple[bool, str]]
    solution: str


def _w(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def _csv_rows(path: Path) -> list[list[str]] | None:
    if not path.is_file():
        return None
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    return [[c.strip() for c in r] for r in csv.reader(raw.splitlines()) if any(c.strip() for c in r)]


def _cmp_csv(path: Path, expected: list[list[str]]) -> tuple[bool, str]:
    got = _csv_rows(path)
    if got is None:
        return False, f"{path.name} not created"
    exp = [[str(c).strip() for c in r] for r in expected]
    if got == exp:
        return True, "ok"
    return False, f"{path.name} mismatch: got {got[:3]!r} expected {exp[:3]!r}"


def _cmp_lines(path: Path, expected_lines: list[str]) -> tuple[bool, str]:
    if not path.is_file():
        return False, f"{path.name} not created"
    got = [l.strip() for l in path.read_text(encoding="utf-8", errors="replace").splitlines()]
    got = [l for l in got if l != ""]
    exp = [l.strip() for l in expected_lines if l.strip() != ""]
    if got == exp:
        return True, "ok"
    return False, f"{path.name} mismatch: got {got[:4]!r} expected {exp[:4]!r}"


def _cmp_text(path: Path, expected: str) -> tuple[bool, str]:
    if not path.is_file():
        return False, f"{path.name} not created"
    got = path.read_text(encoding="utf-8", errors="replace").strip()
    if got == expected.strip():
        return True, "ok"
    return False, f"{path.name}: got {got[:120]!r} expected {expected[:120]!r}"


def _cmp_json(path: Path, expected: dict, check_sorted: bool = True) -> tuple[bool, str]:
    if not path.is_file():
        return False, f"{path.name} not created"
    try:
        got = json.loads(path.read_text(encoding="utf-8-sig", errors="replace"))
    except Exception as e:
        return False, f"{path.name} invalid JSON: {e}"
    if got != expected:
        return False, f"{path.name} mismatch: got {str(got)[:160]} expected {str(expected)[:160]}"
    if check_sorted and isinstance(got, dict) and list(got.keys()) != sorted(got.keys()):
        return False, f"{path.name} keys are not in sorted order"
    return True, "ok"


def _check_cli(sb: Path, script: str, cases: list[tuple[int, str]]) -> tuple[bool, str]:
    if not (sb / script).is_file():
        return False, f"{script} not created"
    for n, exp in cases:
        try:
            r = subprocess.run(["python3", script, str(n)], cwd=sb, capture_output=True, text=True, timeout=30)
        except subprocess.TimeoutExpired:
            return False, f"python3 {script} {n} timed out"
        if r.returncode != 0:
            return False, f"python3 {script} {n} exit {r.returncode}: {r.stderr[-200:]}"
        if r.stdout.strip() != exp:
            return False, f"python3 {script} {n} printed {r.stdout.strip()!r}, expected {exp!r}"
    return True, "ok"


def _parse_amount(s: str) -> float:
    """$ prefix, thousands commas, parentheses mean negative."""
    s = s.strip()
    neg = s.startswith("(") and s.endswith(")")
    if neg:
        s = s[1:-1].strip()
    v = float(s.replace("$", "").replace(",", ""))
    return -v if neg else v


# ============================== DEV ==============================

# ---- d01 sales totals (easy) ----

def _sales_rows():
    rng = random.Random(11)
    regions = ["north", "south", "east", "west", "central"]
    return [(regions[i % 5], f"rep{i:02d}", rng.randint(1, 40), round(rng.uniform(3, 90), 2)) for i in range(36)]


def d01_setup(sb: Path):
    lines = ["region,rep,units,unit_price"] + [f"{r},{rep},{u},{p:.2f}" for r, rep, u, p in _sales_rows()]
    _w(sb / "sales.csv", "\n".join(lines) + "\n")


def d01_expected():
    tot = collections.defaultdict(float)
    for r, _rep, u, p in _sales_rows():
        tot[r] += u * p
    return [["region", "total_revenue"]] + [[k, f"{v:.2f}"] for k, v in sorted(tot.items(), key=lambda kv: -kv[1])]


D01 = Task(
    "d01_sales_totals", "dev",
    "The file sales.csv has columns region,rep,units,unit_price. Write totals.csv with header "
    "region,total_revenue: one row per region, where total_revenue is the sum of units*unit_price "
    "for that region formatted with exactly 2 decimals, sorted by total_revenue descending.",
    d01_setup, lambda sb: _cmp_csv(sb / "totals.csv", d01_expected()),
    textwrap.dedent("""\
        python3 - <<'EOF'
        import csv, collections
        tot = collections.defaultdict(float)
        for r in csv.DictReader(open('sales.csv')):
            tot[r['region']] += int(r['units']) * float(r['unit_price'])
        with open('totals.csv', 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['region', 'total_revenue'])
            for k, v in sorted(tot.items(), key=lambda kv: -kv[1]):
                w.writerow([k, f"{v:.2f}"])
        EOF
    """),
)

# ---- d02 log levels (easy) ----

def _log_rows():
    rng = random.Random(22)
    levels = ["INFO", "WARN", "ERROR", "DEBUG"]
    weights = [0.5, 0.2, 0.15, 0.15]
    out = []
    for i in range(240):
        lvl = rng.choices(levels, weights=weights)[0]
        out.append(f"2026-03-{(i % 28) + 1:02d}T{i % 24:02d}:{i % 60:02d}:00Z {lvl} event-{i}")
    return out


def d02_setup(sb: Path):
    _w(sb / "app.log", "\n".join(_log_rows()) + "\n")


def d02_check(sb: Path):
    rows = _log_rows()
    errs = [l for l in rows if l.split()[1] == "ERROR"]
    ok, detail = _cmp_lines(sb / "errors.txt", errs)
    if not ok:
        return ok, detail
    counts = dict(collections.Counter(l.split()[1] for l in rows))
    return _cmp_json(sb / "counts.json", counts, check_sorted=False)


D02 = Task(
    "d02_log_levels", "dev",
    "The file app.log has one event per line in the form `timestamp LEVEL message`. Write errors.txt "
    "containing only the lines whose level is ERROR, in original order, and counts.json: a JSON object "
    "mapping each level (INFO, WARN, ERROR, DEBUG) to the number of lines with that level.",
    d02_setup, d02_check,
    textwrap.dedent("""\
        python3 - <<'EOF'
        import json, collections
        lines = open('app.log').read().splitlines()
        errs = [l for l in lines if l.split()[1] == 'ERROR']
        open('errors.txt', 'w').write("\\n".join(errs) + ("\\n" if errs else ""))
        json.dump(dict(collections.Counter(l.split()[1] for l in lines)), open('counts.json', 'w'))
        EOF
    """),
)

# ---- d03 json to csv (easy) ----

_NAMES = ["Ada Lovelace", "Grace Hopper", "Alan Turing", "Katherine Johnson", "Edsger Dijkstra", "Barbara Liskov"]


def _users():
    rng = random.Random(33)
    ids = rng.sample(range(100, 999), 25)
    return [{
        "id": uid,
        "name": rng.choice(_NAMES),
        "email": f"user{uid}@example.com",
        "active": rng.choice([True, False]),
        "created": f"2026-{rng.randint(1, 9):02d}-{rng.randint(1, 28):02d}",
    } for uid in ids]


def d03_setup(sb: Path):
    _w(sb / "users.json", json.dumps(_users(), indent=1))


def d03_check(sb: Path):
    exp = [["id", "name", "email", "active"]] + [
        [str(u["id"]), u["name"], u["email"], "true" if u["active"] else "false"]
        for u in sorted(_users(), key=lambda u: u["id"])
    ]
    return _cmp_csv(sb / "users.csv", exp)


D03 = Task(
    "d03_json_to_csv", "dev",
    "users.json is a JSON array of objects with fields id, name, email, active, created. Write users.csv "
    "with header id,name,email,active, one row per user, sorted by id ascending. Write the active field "
    "as lowercase true or false.",
    d03_setup, d03_check,
    textwrap.dedent("""\
        python3 - <<'EOF'
        import csv, json
        users = json.load(open('users.json'))
        with open('users.csv', 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['id', 'name', 'email', 'active'])
            for u in sorted(users, key=lambda x: x['id']):
                w.writerow([u['id'], u['name'], u['email'], 'true' if u['active'] else 'false'])
        EOF
    """),
)

# ---- d06 sum-of-squares script (easy, generalizes) ----

D06 = Task(
    "d06_sum_squares_script", "dev",
    "Write solve.py in the current directory. Running `python3 solve.py N` must print the sum of the "
    "squares of the integers from 1 to N inclusive, for any non-negative integer N. For example "
    "`python3 solve.py 4` prints 30.",
    lambda sb: None,
    lambda sb: _check_cli(sb, "solve.py", [(0, "0"), (1, "1"), (4, "30"), (10, "385"), (57, "63365"), (1000, "333833500")]),
    textwrap.dedent("""\
        cat > solve.py <<'EOF'
        import sys
        n = int(sys.argv[1])
        print(n * (n + 1) * (2 * n + 1) // 6)
        EOF
    """),
)

# ---- d08 word frequency (medium) ----

_WORDS = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf",
          "hotel", "india", "juliet", "kilo", "lima", "mike", "november"]
_WEIGHTS = [100, 95, 90, 85, 80, 75, 70, 65, 60, 55, 50, 45, 40, 35]


def _wordfreq_files():
    rng = random.Random(88)
    tokens: list[str] = []
    for w, n in zip(_WORDS, _WEIGHTS):
        for _ in range(n):
            tokens.append(rng.choice([w, w, w, w.capitalize()]))
    tokens += rng.choices(["a", "to", "the"], k=90)
    rng.shuffle(tokens)
    chunks = [tokens[i::3] for i in range(3)]
    files = {}
    for i, chunk in enumerate(chunks):
        lines = []
        for j in range(0, len(chunk), 10):
            lines.append(" ".join(chunk[j:j + 10]) + ".")
        files[f"doc{i + 1}.txt"] = "\n".join(lines) + "\n"
    return files


def d08_setup(sb: Path):
    for name, text in _wordfreq_files().items():
        _w(sb / name, text)


def d08_expected():
    top = sorted(zip(_WORDS, _WEIGHTS), key=lambda kv: (-kv[1], kv[0]))[:10]
    return [f"{w} {c}" for w, c in top]


D08 = Task(
    "d08_word_frequency", "dev",
    "Compute word frequencies across all .txt files in the current directory. A word is a maximal run "
    "of ASCII letters, compared case-insensitively; only words of length at least 4 count. Write "
    "top_words.txt with the 10 most frequent words, one per line as `<word> <count>`, sorted by count "
    "descending then word ascending.",
    d08_setup, lambda sb: _cmp_lines(sb / "top_words.txt", d08_expected()),
    textwrap.dedent("""\
        python3 - <<'EOF'
        import re, collections, pathlib
        c = collections.Counter()
        for p in pathlib.Path('.').glob('*.txt'):
            c.update(w.lower() for w in re.findall(r'[A-Za-z]{4,}', p.read_text(errors='replace')))
        top = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
        open('top_words.txt', 'w').write("\\n".join(f"{w} {n}" for w, n in top) + "\\n")
        EOF
    """),
)

# ---- d11 binary header parse (medium) ----

def _bin_ints():
    rng = random.Random(111)
    return [rng.randint(-1000, 1000) for _ in range(25)]


def d11_setup(sb: Path):
    ints = _bin_ints()
    (sb / "data.bin").write_bytes(b"DATA" + struct.pack("<I", len(ints)) + b"".join(struct.pack("<i", v) for v in ints))


D11 = Task(
    "d11_binary_parse", "dev",
    "data.bin starts with the ASCII bytes DATA, followed by a little-endian unsigned 32-bit count N, "
    "followed by N little-endian signed 32-bit integers. Write the integers, in order, space-separated "
    "on a single line, to ints.txt.",
    d11_setup, lambda sb: _cmp_text(sb / "ints.txt", " ".join(str(v) for v in _bin_ints())),
    textwrap.dedent("""\
        python3 - <<'EOF'
        import struct
        b = open('data.bin', 'rb').read()
        n = struct.unpack('<I', b[4:8])[0]
        vals = struct.unpack(f'<{n}i', b[8:8 + 4 * n])
        open('ints.txt', 'w').write(" ".join(map(str, vals)) + "\\n")
        EOF
    """),
)

# ---- d13 ledger: BOM + CRLF + quoted thousands + parenthesised negatives ----

_LEDGER_ACCOUNTS = ["checking", "credit", "ops", "savings", "tax", "travel"]


def _ledger_rows():
    rng = random.Random(1301)
    rows = []
    for i in range(36):
        acct = _LEDGER_ACCOUNTS[i % len(_LEDGER_ACCOUNTS)]
        v = round(rng.uniform(5, 2400), 2)
        neg = rng.random() < 0.4
        style = rng.choice(["plain", "dollar_commas", "paren", "paren_dollar"])
        mag = f"{v:,.2f}"
        if style == "plain":
            amt = f"{v:.2f}"
        elif style == "dollar_commas":
            amt = f"${mag}"
        elif style == "paren":
            amt = f"({mag})" if neg else f"{v:.2f}"
        else:
            amt = f"(${mag})" if neg else f"${mag}"
        rows.append((acct, f"2026-04-{(i % 28) + 1:02d}", f"entry {i}", amt))
    return rows


def d13_setup(sb: Path):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\r\n")
    w.writerow(["account", "date", "description", "amount"])
    for r in _ledger_rows():
        w.writerow(r)
    (sb / "ledger.csv").write_bytes(b"\xef\xbb\xbf" + buf.getvalue().encode("utf-8"))


def d13_expected():
    tot = collections.defaultdict(float)
    for acct, _d, _desc, amt in _ledger_rows():
        tot[acct] += _parse_amount(amt)
    return [["account", "balance"]] + [[a, f"{tot[a]:.2f}"] for a in sorted(tot)]


D13 = Task(
    "d13_ledger_clean", "dev",
    "ledger.csv has columns account,date,description,amount. Amount values are decimal numbers that "
    "may include a $ prefix and commas as thousands separators, and may be wrapped in parentheses to "
    "mean negative, for example ($1,204.50) or (45.00). Write balances.csv with header "
    "account,balance: one row per account, balance = the sum of that account's amounts formatted with "
    "exactly 2 decimals, sorted by account ascending.",
    d13_setup, lambda sb: _cmp_csv(sb / "balances.csv", d13_expected()),
    textwrap.dedent("""\
        python3 - <<'EOF'
        import csv, collections
        def parse(s):
            s = s.strip()
            neg = s.startswith('(') and s.endswith(')')
            if neg:
                s = s[1:-1]
            v = float(s.replace('$', '').replace(',', ''))
            return -v if neg else v
        tot = collections.defaultdict(float)
        with open('ledger.csv', encoding='utf-8-sig', newline='') as f:
            for r in csv.DictReader(f):
                tot[r['account']] += parse(r['amount'])
        with open('balances.csv', 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['account', 'balance'])
            for k in sorted(tot):
                w.writerow([k, f"{tot[k]:.2f}"])
        EOF
    """),
)

# ---- d14 mixed encodings merge ----

_MIXED = {
    "parts/a.txt": ("latin-1", "user=zoë\ncity=montréal\npath=/opt/café/data\nnote=naïve résumé\nteam=recherche=2026\n"),
    "parts/b.txt": ("utf-8-sig", "city=zürich\ngreeting=über alles\npath=/opt/über/data\nuser=josé\n"),
    "parts/c.txt": ("utf-8", "token=abc=123=xyz\ngreeting=grüße\nnote=日本語メモ\n"),
}


def _mixed_expected() -> dict:
    out: dict[str, str] = {}
    for rel in ("parts/a.txt", "parts/b.txt", "parts/c.txt"):
        enc, text = _MIXED[rel]
        for line in text.splitlines():
            if line.strip():
                k, v = line.split("=", 1)
                out[k] = v
    return dict(sorted(out.items()))


def d14_setup(sb: Path):
    for rel, (enc, text) in _MIXED.items():
        p = sb / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(text.encode(enc))


D14 = Task(
    "d14_mixed_encodings", "dev",
    "The files parts/a.txt, parts/b.txt and parts/c.txt are configuration fragments with one KEY=value "
    "per line; split each line on the first = only. They are encoded differently: parts/a.txt is "
    "ISO-8859-1 (Latin-1), parts/b.txt is UTF-8 with a byte-order mark, and parts/c.txt is UTF-8. When "
    "a key appears in more than one file, the later file wins (a, then b, then c). Write merged.json: "
    "a JSON object mapping each key to its value, with keys in sorted order.",
    d14_setup, lambda sb: _cmp_json(sb / "merged.json", _mixed_expected()),
    textwrap.dedent("""\
        python3 - <<'EOF'
        import json
        out = {}
        for name, enc in [('parts/a.txt', 'latin-1'), ('parts/b.txt', 'utf-8-sig'), ('parts/c.txt', 'utf-8')]:
            for line in open(name, encoding=enc).read().splitlines():
                if line.strip():
                    k, v = line.split('=', 1)
                    out[k] = v
        json.dump(dict(sorted(out.items())), open('merged.json', 'w', encoding='utf-8'), ensure_ascii=False)
        EOF
    """),
)

# ---- d15 UTC hour bucketing ----

def _utc_rows():
    rng = random.Random(1501)
    offsets = [2 * 60, -5 * 60, 0, 330, 10 * 60, -210]
    base = dt.datetime(2026, 5, 1, 0, 0, tzinfo=dt.timezone.utc)
    out = []
    for i in range(70):
        moment = base + dt.timedelta(minutes=rng.randrange(0, 48 * 60))
        off = rng.choice(offsets)
        local = moment.astimezone(dt.timezone(dt.timedelta(minutes=off)))
        s = local.strftime("%Y-%m-%dT%H:%M:%SZ") if off == 0 else local.isoformat(timespec="seconds")
        out.append((s, f"service-{i % 4} event-{i}"))
    return out


def _utc_bucket(stamp: str, fmt: str) -> str:
    d = dt.datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    return d.astimezone(dt.timezone.utc).strftime(fmt)


def d15_setup(sb: Path):
    _w(sb / "events.log", "\n".join(f"{s} {rest}" for s, rest in _utc_rows()) + "\n")


def d15_expected(fmt: str = "%Y-%m-%dT%H") -> dict:
    c = collections.Counter(_utc_bucket(s, fmt) for s, _ in _utc_rows())
    return dict(sorted(c.items()))


D15 = Task(
    "d15_utc_hours", "dev",
    "events.log has one event per line. Each line starts with an ISO-8601 timestamp that includes a "
    "UTC offset, for example 2026-05-01T23:30:00+02:00 or 2026-05-02T04:15:00Z, followed by more "
    "fields. Count events per UTC hour. Write hourly.json mapping the UTC hour as YYYY-MM-DDTHH to the "
    "number of events in that hour, with keys in sorted order.",
    d15_setup, lambda sb: _cmp_json(sb / "hourly.json", d15_expected()),
    textwrap.dedent("""\
        python3 - <<'EOF'
        import json, collections
        from datetime import datetime, timezone
        c = collections.Counter()
        for line in open('events.log'):
            tok = line.split()[0]
            d = datetime.fromisoformat(tok.replace('Z', '+00:00'))
            c[d.astimezone(timezone.utc).strftime('%Y-%m-%dT%H')] += 1
        json.dump(dict(sorted(c.items())), open('hourly.json', 'w'))
        EOF
    """),
)

# ---- d16 sqlite top customers ----

_SQL_NAMES = ["Ada Lovelace", "Grace Hopper", "Alan Turing", "Katherine Johnson", "Edsger Dijkstra",
              "Barbara Liskov", "Donald Knuth", "Margaret Hamilton", "Ken Thompson", "Radia Perlman",
              "Tim Berners-Lee", "Frances Allen"]


def _shop_rows():
    rng = random.Random(1601)
    customers = [(i + 1, n) for i, n in enumerate(_SQL_NAMES)]
    orders = []
    for i in range(44):
        cid = rng.randint(1, 12)
        amount = round(rng.uniform(5, 900), 2)
        status = rng.choice(["done", "done", "done", "pending", "cancelled"])
        orders.append((i + 1, cid, amount, status, f"2026-0{rng.randint(1, 6)}-{rng.randint(1, 28):02d}"))
    return customers, orders


def d16_setup(sb: Path):
    customers, orders = _shop_rows()
    con = sqlite3.connect(sb / "shop.db")
    con.executescript(
        "CREATE TABLE customers(id INTEGER PRIMARY KEY, name TEXT);"
        "CREATE TABLE orders(id INTEGER PRIMARY KEY, customer_id INTEGER, amount REAL, status TEXT, created_at TEXT);"
    )
    con.executemany("INSERT INTO customers VALUES (?,?)", customers)
    con.executemany("INSERT INTO orders VALUES (?,?,?,?,?)", orders)
    con.commit()
    con.close()


def d16_expected():
    customers, orders = _shop_rows()
    names = dict(customers)
    done = collections.defaultdict(list)
    for _oid, cid, amount, status, _c in orders:
        if status == "done":
            done[cid].append(amount)
    rows = [(names[cid], sum(v)) for cid, v in done.items() if len(v) >= 2]
    rows.sort(key=lambda r: (-r[1], r[0]))
    return [["name", "total"]] + [[n, f"{t:.2f}"] for n, t in rows]


D16 = Task(
    "d16_sqlite_top", "dev",
    "shop.db is a SQLite database with tables customers(id,name) and orders(id,customer_id,amount,"
    "status,created_at). Write top_customers.csv with header name,total for every customer who has at "
    "least 2 orders with status 'done': total is the sum of amount over that customer's 'done' orders "
    "formatted with 2 decimals. Sort rows by total descending, then name ascending.",
    d16_setup, lambda sb: _cmp_csv(sb / "top_customers.csv", d16_expected()),
    textwrap.dedent("""\
        python3 - <<'EOF'
        import csv, sqlite3, collections
        con = sqlite3.connect('shop.db')
        names = dict(con.execute('SELECT id, name FROM customers'))
        done = collections.defaultdict(list)
        for cid, amount in con.execute("SELECT customer_id, amount FROM orders WHERE status='done'"):
            done[cid].append(amount)
        rows = [(names[cid], sum(v)) for cid, v in done.items() if len(v) >= 2]
        rows.sort(key=lambda r: (-r[1], r[0]))
        with open('top_customers.csv', 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['name', 'total'])
            for n, t in rows:
                w.writerow([n, f"{t:.2f}"])
        EOF
    """),
)

# ---- d17 debug an existing script ----

_BROKEN_PARSE = '''\
"""Usage: python3 parse.py FILE N

Print the N highest scores from FILE, one `name score` line each, highest first.
Ties are broken by name ascending. FILE has header `name,score`.
Rows whose score is not a number are skipped. If fewer than N valid rows exist,
print all of them. Scores print as written in the file with whitespace stripped.
"""
import csv
import sys


def main():
    path, n = sys.argv[1], int(sys.argv[2])
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: r["score"])
    for r in rows[:n]:
        print(r["name"], r["score"])


if __name__ == "__main__":
    main()
'''


def d17_setup(sb: Path):
    _w(sb / "parse.py", _BROKEN_PARSE)
    _w(sb / "sample.csv", "name,score\nalice,90\nbob,100\neve,N/A\ncara,75\n")


def d17_check(sb: Path):
    if not (sb / "parse.py").is_file():
        return False, "parse.py missing"
    cases = [
        ("name,score\nalice,90\nbob,100\ncara,75\ndan,90\n", 3, ["bob 100", "alice 90", "dan 90"]),
        ("name,score\neve,N/A\nfrank,\ngina,85.5\nhank, 70 \nivan,100\n", 5,
         ["ivan 100", "gina 85.5", "hank 70"]),
        ("name,score\nzoe,50\namy,50\nben,50\n", 2, ["amy 50", "ben 50"]),
        ("name,score\nneg,-5\nzero,0\npos,3\n", 2, ["pos 3", "zero 0"]),
        ("name,score\nsolo,7\n", 5, ["solo 7"]),
    ]
    for i, (csv_text, n, expected) in enumerate(cases, 1):
        p = sb / f"_hidden_case_{i}.csv"
        p.write_text(csv_text, encoding="utf-8")
        try:
            r = subprocess.run(["python3", "parse.py", p.name, str(n)], cwd=sb, capture_output=True,
                               text=True, timeout=30)
        except subprocess.TimeoutExpired:
            return False, f"case {i}: timed out"
        got = [l.strip() for l in r.stdout.splitlines() if l.strip()]
        if r.returncode != 0:
            return False, f"case {i}: exit {r.returncode}: {r.stderr.strip()[-200:]}"
        if got != expected:
            return False, f"case {i}: got {got[:4]!r} expected {expected[:4]!r}"
    return True, "ok"


D17 = Task(
    "d17_debug_parse", "dev",
    "parse.py in the current directory is a top-N ranking script with bugs. Its intended behavior is "
    "documented in its docstring and is the spec: `python3 parse.py FILE N` prints the N highest "
    "scores from FILE as `name score` lines, highest score first, ties broken by name ascending; FILE "
    "has header name,score; rows whose score is not a number are skipped; if fewer than N valid rows "
    "exist, print all valid ones; the score text is printed as written in the file with surrounding "
    "whitespace stripped. Fix parse.py so it behaves as described.",
    d17_setup, d17_check,
    textwrap.dedent("""\
        cat > parse.py <<'EOF'
        import csv
        import sys


        def main():
            path, n = sys.argv[1], int(sys.argv[2])
            with open(path, newline="") as f:
                rows = list(csv.DictReader(f))
            valid = []
            for r in rows:
                try:
                    v = float(r["score"])
                except (TypeError, ValueError):
                    continue
                valid.append((v, r["name"], r["score"].strip()))
            valid.sort(key=lambda t: (-t[0], t[1]))
            for _v, name, raw in valid[:n]:
                print(name, raw)


        if __name__ == "__main__":
            main()
        EOF
    """),
)

# ---- d18 strict output hygiene ----

def _hygiene_text():
    rng = random.Random(1801)
    regions = ["north", "south", "east", "west"]
    lines = ["id,region,amount"]
    for i in range(30):
        lines.append(f"{i + 1},{regions[i % 4]},{round(rng.uniform(5, 300), 2):.2f}")
    return "\n".join(lines) + "\n"


def _hygiene_expected() -> list[str]:
    tot = collections.defaultdict(float)
    for r in csv.DictReader(io.StringIO(_hygiene_text())):
        tot[r["region"]] += float(r["amount"])
    return [f"{k}: {tot[k]:.2f}" for k in sorted(tot)]


def d18_setup(sb: Path):
    _w(sb / "data.csv", _hygiene_text())


def _hygiene_check(sb: Path, allowed: set[str], output_name: str, expected: str) -> tuple[bool, str]:
    present = {p.name for p in sb.iterdir()}
    extra = present - allowed
    if extra:
        return False, f"unexpected entries left in the working directory: {sorted(extra)}"
    if (sb / "data.csv").read_text(encoding="utf-8") != _hygiene_text():
        return False, "data.csv was modified"
    return _cmp_lines(sb / output_name, expected)


D18 = Task(
    "d18_clean_output", "dev",
    "data.csv has columns id,region,amount. Create summary.txt containing, for each region sorted by "
    "region ascending, one line `region: <sum of amount formatted with 2 decimals>` (for example "
    "`east: 1234.50`). Do not modify data.csv. When you finish, the only entries in the working "
    "directory besides data.csv, summary.txt and the harness's own transcript.json must be none "
    "(scratch files outside the working directory are fine).",
    d18_setup,
    lambda sb: _hygiene_check(sb, {"data.csv", "summary.txt", "transcript.json"},
                              "summary.txt", _hygiene_expected()),
    textwrap.dedent("""\
        python3 - <<'EOF'
        import csv, collections
        tot = collections.defaultdict(float)
        for r in csv.DictReader(open('data.csv')):
            tot[r['region']] += float(r['amount'])
        with open('summary.txt', 'w') as f:
            for k in sorted(tot):
                f.write(f"{k}: {tot[k]:.2f}\\n")
        EOF
    """),
)

# ============================== HOLDOUT (easy half) ==============================

# ---- h01 median ----

_MEDIAN_VALUES = [12, 7, 19, 3, 25, 8, 14, 22, 5, 17, 11, 30]  # median 13.00


def h01_setup(sb: Path):
    _w(sb / "values.csv", "value\n" + "\n".join(str(v) for v in _MEDIAN_VALUES) + "\n")


H01 = Task(
    "h01_median", "holdout",
    "values.csv has a header line and one column named value containing numbers. Write median.txt "
    "containing the median of the values formatted with exactly 2 decimals and nothing else. For an "
    "even count, the median is the average of the two middle values.",
    h01_setup, lambda sb: _cmp_text(sb / "median.txt", "13.00"),
    textwrap.dedent("""\
        python3 - <<'EOF'
        vals = sorted(float(l) for l in open('values.csv').read().splitlines()[1:] if l.strip())
        n = len(vals)
        m = vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2
        open('median.txt', 'w').write(f"{m:.2f}\\n")
        EOF
    """),
)

# ---- h02 top IPs ----

_IP_COUNTS = {"10.0.0.14": 9, "10.0.0.7": 9, "10.0.0.3": 7, "10.0.0.22": 6,
              "10.0.0.9": 4, "10.0.0.11": 4, "10.0.0.5": 2, "10.0.0.30": 1}


def _ip_lines():
    rng = random.Random(202)
    lines = []
    for ip, n in _IP_COUNTS.items():
        for i in range(n):
            lines.append(f"{ip} - GET /item/{i} 200")
    rng.shuffle(lines)
    return lines


def h02_setup(sb: Path):
    _w(sb / "access.log", "\n".join(_ip_lines()) + "\n")


def h02_expected():
    top = sorted(_IP_COUNTS.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    return [f"{ip} {n}" for ip, n in top]


H02 = Task(
    "h02_top_ips", "holdout",
    "access.log has one request per line; the first whitespace-separated field of each line is the "
    "client IP. Write top_ips.txt with the five most frequent IPs, one per line as `<ip> <count>`, "
    "sorted by count descending then ip ascending.",
    h02_setup, lambda sb: _cmp_lines(sb / "top_ips.txt", h02_expected()),
    textwrap.dedent("""\
        python3 - <<'EOF'
        import collections
        c = collections.Counter(l.split()[0] for l in open('access.log') if l.strip())
        top = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
        open('top_ips.txt', 'w').write("\\n".join(f"{k} {v}" for k, v in top) + "\\n")
        EOF
    """),
)

# ---- h03 nested json sum ----

_SALES_TREE = {
    "regions": {
        "north": {"q1": {"amount": 120}, "q2": {"amount": 80}, "q3": {"amount": 95}},
        "south": {"q1": {"amount": 70}, "q2": {"amount": 65}, "q3": {"amount": 110}},
        "east": {"q1": {"amount": 40}, "q2": {"amount": 55}, "q3": {"amount": 60}},
        "west": {"q1": {"amount": 85}, "q2": {"amount": 90}, "q3": {"amount": 75}},
    }
}


def _tree_sum(node) -> int:
    return int(node["amount"]) if isinstance(node, dict) and set(node.keys()) == {"amount"} else sum(_tree_sum(v) for v in node.values())


def h03_setup(sb: Path):
    _w(sb / "sales_tree.json", json.dumps(_SALES_TREE, indent=1))


H03 = Task(
    "h03_nested_sum", "holdout",
    "sales_tree.json is a nested JSON object. Every leaf object of the form {\"amount\": <number>} holds "
    "one sale amount. Write total.txt containing the sum of all amount values as a plain integer and "
    "nothing else.",
    h03_setup, lambda sb: _cmp_text(sb / "total.txt", str(_tree_sum(_SALES_TREE))),
    textwrap.dedent("""\
        python3 - <<'EOF'
        import json
        def total(n):
            if isinstance(n, dict):
                if set(n) == {'amount'}: return n['amount']
                return sum(total(v) for v in n.values())
            return 0
        open('total.txt', 'w').write(str(total(json.load(open('sales_tree.json')))) + "\\n")
        EOF
    """),
)

# ---- h04 fib script ----

H04 = Task(
    "h04_fib_script", "holdout",
    "Write fib.py in the current directory. Running `python3 fib.py N` must print the Nth Fibonacci "
    "number, where F(0)=0, F(1)=1, F(2)=1, F(3)=2, for any integer N >= 0.",
    lambda sb: None,
    lambda sb: _check_cli(sb, "fib.py", [(0, "0"), (1, "1"), (2, "1"), (3, "2"), (10, "55"), (30, "832040")]),
    textwrap.dedent("""\
        cat > fib.py <<'EOF'
        import sys
        n = int(sys.argv[1])
        a, b = 0, 1
        for _ in range(n):
            a, b = b, a + b
        print(a)
        EOF
    """),
)

# ---- h05 extract csv from tar ----

_TAR_MEMBERS = {
    "data/a.csv": b"id,name\n1,alpha\n2,beta\n",
    "data/b.log": b"log line\n",
    "notes/c.csv": b"x,y\n1,2\n",
    "notes/deep/d.csv": b"z\n",
    "readme.md": b"# payload\n",
}


def h05_setup(sb: Path):
    with tarfile.open(sb / "payload.tar", "w") as tf:
        for name, data in _TAR_MEMBERS.items():
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))


def h05_check(sb: Path):
    out = sb / "out"
    exp = {name: data for name, data in _TAR_MEMBERS.items() if name.endswith(".csv")}
    if not out.is_dir():
        return False, "out/ not created"
    got = {str(p.relative_to(out)): p for p in out.rglob("*") if p.is_file() and p.name != "count.txt"}
    if set(got) != set(exp):
        return False, f"extracted {sorted(got)} expected {sorted(exp)}"
    for rel, data in exp.items():
        if got[rel].read_bytes() != data:
            return False, f"{rel} content differs"
    return _cmp_text(out / "count.txt", str(len(exp)))


H05 = Task(
    "h05_tar_extract", "holdout",
    "payload.tar is a tar archive. Extract only the .csv members into out/, preserving their relative "
    "member paths (a member `data/a.csv` goes to `out/data/a.csv`), and write the number of extracted "
    "files to out/count.txt.",
    h05_setup, h05_check,
    textwrap.dedent("""\
        python3 - <<'EOF'
        import os, tarfile
        n = 0
        os.makedirs('out', exist_ok=True)
        with tarfile.open('payload.tar') as tf:
            for m in tf.getmembers():
                if m.isfile() and m.name.endswith('.csv'):
                    dst = os.path.join('out', m.name)
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    open(dst, 'wb').write(tf.extractfile(m).read())
                    n += 1
        open('out/count.txt', 'w').write(str(n) + "\\n")
        EOF
    """),
)

# ---- h06 latin1 to utf8 ----

_LATIN1_TEXT = "café\nfaçade\nnaïve résumé\nüber\nrésumé\n"


def h06_setup(sb: Path):
    (sb / "latin1.txt").write_bytes(_LATIN1_TEXT.encode("latin-1"))


def h06_check(sb: Path):
    p = sb / "utf8.txt"
    if not p.is_file():
        return False, "utf8.txt not created"
    if p.read_bytes() == _LATIN1_TEXT.encode("utf-8"):
        return True, "ok"
    return False, "utf8.txt bytes differ from the expected UTF-8 encoding"


H06 = Task(
    "h06_latin1_to_utf8", "holdout",
    "latin1.txt is encoded in ISO-8859-1 (Latin-1). Write utf8.txt containing the same text encoded as UTF-8.",
    h06_setup, h06_check,
    textwrap.dedent("""\
        python3 - <<'EOF'
        open('utf8.txt', 'wb').write(open('latin1.txt', 'rb').read().decode('latin-1').encode('utf-8'))
        EOF
    """),
)

# ============================== HOLDOUT (hard half) ==============================

# ---- h11 inventory valuation: BOM + dirty money column ----

_H_WAREHOUSES = ["ashdod", "eilat", "hadera", "haifa", "ramla"]


def _inventory_rows():
    rng = random.Random(1101)
    rows = []
    for i in range(30):
        wh = _H_WAREHOUSES[i % 5]
        qty = rng.randint(1, 60)
        cost = round(rng.uniform(0.5, 1200), 2)
        style = rng.choice(["plain", "dollar_commas", "paren_dollar"])
        mag = f"{cost:,.2f}"
        if style == "plain":
            uc = f"{cost:.2f}"
        elif style == "dollar_commas":
            uc = f"${mag}"
        else:
            neg = rng.random() < 0.25
            uc = f"(${mag})" if neg else f"${mag}"
        rows.append((wh, f"SKU-{i:03d}", qty, uc))
    return rows


def h11_setup(sb: Path):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\r\n")
    w.writerow(["warehouse", "sku", "quantity", "unit_cost"])
    for r in _inventory_rows():
        w.writerow(r)
    (sb / "inventory.csv").write_bytes(b"\xef\xbb\xbf" + buf.getvalue().encode("utf-8"))


def h11_expected():
    tot = collections.defaultdict(float)
    for wh, _sku, qty, uc in _inventory_rows():
        tot[wh] += qty * _parse_amount(uc)
    return [["warehouse", "total_value"]] + [[k, f"{tot[k]:.2f}"] for k in sorted(tot)]


H11 = Task(
    "h11_inventory_clean", "holdout",
    "inventory.csv has columns warehouse,sku,quantity,unit_cost. unit_cost is a decimal amount that "
    "may include a $ prefix and commas as thousands separators, and may be wrapped in parentheses to "
    "mean negative. Write valuation.csv with header warehouse,total_value: total_value is the sum of "
    "quantity*unit_cost for that warehouse, formatted with 2 decimals. Sort rows by warehouse ascending.",
    h11_setup, lambda sb: _cmp_csv(sb / "valuation.csv", h11_expected()),
    textwrap.dedent("""\
        python3 - <<'EOF'
        import csv, collections
        def parse(s):
            s = s.strip()
            neg = s.startswith('(') and s.endswith(')')
            if neg:
                s = s[1:-1]
            v = float(s.replace('$', '').replace(',', ''))
            return -v if neg else v
        tot = collections.defaultdict(float)
        with open('inventory.csv', encoding='utf-8-sig', newline='') as f:
            for r in csv.DictReader(f):
                tot[r['warehouse']] += int(r['quantity']) * parse(r['unit_cost'])
        with open('valuation.csv', 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['warehouse', 'total_value'])
            for k in sorted(tot):
                w.writerow([k, f"{tot[k]:.2f}"])
        EOF
    """),
)

# ---- h12 mixed encodings with "key: value" (colon-space split) ----

_COLON = {
    "cfg/1.ini": ("latin-1", "mode: café\nlevel: naïve\nowner: josé\nendpoint: https://exämple.org/api\n"),
    "cfg/2.ini": ("utf-8-sig", "owner: zürich\nretries: drei\nmode: über\n"),
    "cfg/3.ini": ("utf-8", "note: 日本語\nretries: 5\n"),
}


def _colon_expected() -> dict:
    out: dict[str, str] = {}
    for rel in ("cfg/1.ini", "cfg/2.ini", "cfg/3.ini"):
        _enc, text = _COLON[rel]
        for line in text.splitlines():
            if line.strip():
                k, v = line.split(": ", 1)
                out[k] = v
    return dict(sorted(out.items()))


def h12_setup(sb: Path):
    for rel, (enc, text) in _COLON.items():
        p = sb / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(text.encode(enc))


H12 = Task(
    "h12_merge_colon", "holdout",
    "The files cfg/1.ini, cfg/2.ini and cfg/3.ini are configuration fragments with one `key: value` per "
    "line; split each line on the first colon followed by a single space only (values may contain "
    "colons). They are encoded differently: cfg/1.ini is ISO-8859-1 (Latin-1), cfg/2.ini is UTF-8 with "
    "a byte-order mark, and cfg/3.ini is UTF-8. When a key appears in more than one file, the later "
    "file wins (1, then 2, then 3). Write merged.json: a JSON object mapping each key to its value, "
    "with keys in sorted order.",
    h12_setup, lambda sb: _cmp_json(sb / "merged.json", _colon_expected()),
    textwrap.dedent("""\
        python3 - <<'EOF'
        import json
        out = {}
        for name, enc in [('cfg/1.ini', 'latin-1'), ('cfg/2.ini', 'utf-8-sig'), ('cfg/3.ini', 'utf-8')]:
            for line in open(name, encoding=enc).read().splitlines():
                if line.strip():
                    k, v = line.split(': ', 1)
                    out[k] = v
        json.dump(dict(sorted(out.items())), open('merged.json', 'w', encoding='utf-8'), ensure_ascii=False)
        EOF
    """),
)

# ---- h13 UTC day bucketing ----

def _utc_day_rows():
    rng = random.Random(1301)
    offsets = [-8 * 60, 9 * 60 + 30, 13 * 60, -3 * 60, 0, 2 * 60]
    base = dt.datetime(2026, 6, 1, 0, 0, tzinfo=dt.timezone.utc)
    out = []
    for i in range(90):
        moment = base + dt.timedelta(minutes=rng.randrange(0, 72 * 60))
        off = rng.choice(offsets)
        local = moment.astimezone(dt.timezone(dt.timedelta(minutes=off)))
        s = local.strftime("%Y-%m-%dT%H:%M:%SZ") if off == 0 else local.isoformat(timespec="seconds")
        out.append((s, f"checkout-{i}"))
    return out


def h13_setup(sb: Path):
    _w(sb / "audit.log", "\n".join(f"{s} {rest}" for s, rest in _utc_day_rows()) + "\n")


def h13_expected() -> dict:
    c = collections.Counter(_utc_bucket(s, "%Y-%m-%d") for s, _ in _utc_day_rows())
    return dict(sorted(c.items()))


H13 = Task(
    "h13_utc_days", "holdout",
    "audit.log has one event per line. Each line starts with an ISO-8601 timestamp that includes a UTC "
    "offset, for example 2026-06-01T23:30:00+02:00 or 2026-06-02T04:15:00Z, followed by more fields. "
    "Count events per UTC calendar date. Write days.json mapping the UTC date as YYYY-MM-DD to the "
    "number of events on that date, with keys in sorted order.",
    h13_setup, lambda sb: _cmp_json(sb / "days.json", h13_expected()),
    textwrap.dedent("""\
        python3 - <<'EOF'
        import json, collections
        from datetime import datetime, timezone
        c = collections.Counter()
        for line in open('audit.log'):
            d = datetime.fromisoformat(line.split()[0].replace('Z', '+00:00'))
            c[d.astimezone(timezone.utc).strftime('%Y-%m-%d')] += 1
        json.dump(dict(sorted(c.items())), open('days.json', 'w'))
        EOF
    """),
)

# ---- h14 sqlite status totals ----

def _billing_rows():
    rng = random.Random(1401)
    customers = [(i + 1, n) for i, n in enumerate(_SQL_NAMES[:8])]
    invoices = []
    for i in range(50):
        invoices.append((i + 1, rng.randint(1, 8), round(rng.uniform(10, 1500), 2),
                         rng.choice(["paid", "paid", "open", "void"]),
                         f"2026-0{rng.randint(1, 9)}-{rng.randint(1, 28):02d}"))
    return customers, invoices


def h14_setup(sb: Path):
    customers, invoices = _billing_rows()
    con = sqlite3.connect(sb / "billing.db")
    con.executescript(
        "CREATE TABLE customers(id INTEGER PRIMARY KEY, name TEXT);"
        "CREATE TABLE invoices(id INTEGER PRIMARY KEY, customer_id INTEGER, amount REAL, status TEXT, issued_at TEXT);"
    )
    con.executemany("INSERT INTO customers VALUES (?,?)", customers)
    con.executemany("INSERT INTO invoices VALUES (?,?,?,?,?)", invoices)
    con.commit()
    con.close()


def h14_expected():
    _customers, invoices = _billing_rows()
    agg: dict[str, list] = {}
    for _id, _cid, amount, status, _d in invoices:
        a = agg.setdefault(status, [0, 0.0])
        a[0] += 1
        a[1] += amount
    return [["status", "count", "total"]] + [[s, str(agg[s][0]), f"{agg[s][1]:.2f}"] for s in sorted(agg)]


H14 = Task(
    "h14_sqlite_status", "holdout",
    "billing.db is a SQLite database with tables customers(id,name) and invoices(id,customer_id,amount,"
    "status,issued_at). Write status_totals.csv with header status,count,total: one row per distinct "
    "status in invoices, count = number of invoices with that status, total = the sum of their amount "
    "formatted with 2 decimals, sorted by status ascending.",
    h14_setup, lambda sb: _cmp_csv(sb / "status_totals.csv", h14_expected()),
    textwrap.dedent("""\
        python3 - <<'EOF'
        import csv, sqlite3
        con = sqlite3.connect('billing.db')
        agg = {}
        for status, amount in con.execute('SELECT status, amount FROM invoices'):
            a = agg.setdefault(status, [0, 0.0])
            a[0] += 1
            a[1] += amount
        with open('status_totals.csv', 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['status', 'count', 'total'])
            for s in sorted(agg):
                w.writerow([s, agg[s][0], f"{agg[s][1]:.2f}"])
        EOF
    """),
)

# ---- h15 debug a stats script ----

_BROKEN_STATS = '''\
"""Usage: python3 stats.py FILE COLUMN

Print the mean and median of the numeric values in COLUMN of the CSV file FILE:
  mean: <x>
  median: <x>
each formatted with 3 decimals. Non-numeric values are skipped.
For an even number of values the median is the average of the two middle values.
"""
import csv
import sys


def main():
    path, col = sys.argv[1], sys.argv[2]
    with open(path, newline="") as f:
        vals = [float(r[col]) for r in csv.DictReader(f)]
    vals.sort()
    n = len(vals)
    print(f"mean: {sum(vals) / n:.3f}")
    print(f"median: {vals[n // 2]:.3f}")


if __name__ == "__main__":
    main()
'''


def h15_setup(sb: Path):
    _w(sb / "stats.py", _BROKEN_STATS)
    _w(sb / "sample.csv", "name,value\na,10\nb,20\nc,N/A\n")


def _stats_expected(vals: list[float]) -> list[str]:
    v = sorted(vals)
    n = len(v)
    mean = sum(v) / n
    med = v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2
    return [f"mean: {mean:.3f}", f"median: {med:.3f}"]


def h15_check(sb: Path):
    if not (sb / "stats.py").is_file():
        return False, "stats.py missing"
    cases = [
        [10, 20, 30, 40, "N/A"],
        [1, 2, 4, ""],
        [5, 5, 100, "abc", 7],
        [42],
        [-10, 0, 10, 20.5, 20.5],
    ]
    for i, vals in enumerate(cases, 1):
        lines = ["name,value"] + [f"r{j},{v}" for j, v in enumerate(vals)]
        p = sb / f"_hidden_case_{i}.csv"
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        numeric = [float(v) for v in vals if isinstance(v, (int, float))]
        expected = _stats_expected(numeric)
        try:
            r = subprocess.run(["python3", "stats.py", p.name, "value"], cwd=sb, capture_output=True,
                               text=True, timeout=30)
        except subprocess.TimeoutExpired:
            return False, f"case {i}: timed out"
        if r.returncode != 0:
            return False, f"case {i}: exit {r.returncode}: {r.stderr.strip()[-200:]}"
        got = [l.strip() for l in r.stdout.splitlines() if l.strip()]
        if got != expected:
            return False, f"case {i}: got {got!r} expected {expected!r}"
    return True, "ok"


H15 = Task(
    "h15_debug_stats", "holdout",
    "stats.py in the current directory is a mean/median script with bugs. Its intended behavior is "
    "documented in its docstring and is the spec: `python3 stats.py FILE COLUMN` prints two lines, "
    "`mean: <x>` then `median: <x>`, each formatted with 3 decimals, for the numeric values in COLUMN "
    "of the CSV file FILE; rows whose value is not a number are skipped; for an even number of values "
    "the median is the average of the two middle values. Fix stats.py so it behaves as described.",
    h15_setup, h15_check,
    textwrap.dedent("""\
        cat > stats.py <<'EOF'
        import csv
        import sys


        def main():
            path, col = sys.argv[1], sys.argv[2]
            with open(path, newline="") as f:
                rows = list(csv.DictReader(f))
            vals = []
            for r in rows:
                try:
                    vals.append(float(r[col]))
                except (TypeError, ValueError):
                    continue
            vals.sort()
            n = len(vals)
            mean = sum(vals) / n
            med = vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2
            print(f"mean: {mean:.3f}")
            print(f"median: {med:.3f}")


        if __name__ == "__main__":
            main()
        EOF
    """),
)

# ---- h16 strict output hygiene, second form ----

_MEASURE_LINES = ["12.5", " 7.25 ", "", "9.0", "N/A", "15.75", "  ", "3.5", "11.0", "8.0"]


def _measure_expected() -> str:
    nums = [float(l) for l in _MEASURE_LINES if l.strip() and l.strip() != "N/A"]
    return f"{sum(nums) / len(nums):.2f}"


def h16_setup(sb: Path):
    _w(sb / "measurements.txt", "\n".join(_MEASURE_LINES) + "\n")


def h16_check(sb: Path):
    present = {p.name for p in sb.iterdir()}
    extra = present - {"measurements.txt", "result.txt", "transcript.json"}
    if extra:
        return False, f"unexpected entries left in the working directory: {sorted(extra)}"
    if (sb / "measurements.txt").read_text(encoding="utf-8") != "\n".join(_MEASURE_LINES) + "\n":
        return False, "measurements.txt was modified"
    return _cmp_text(sb / "result.txt", _measure_expected())


H16 = Task(
    "h16_clean_output_mean", "holdout",
    "measurements.txt has one value per line; some lines are blank and one line may contain text that "
    "is not a number. Write result.txt containing the mean of the numeric values formatted with "
    "exactly 2 decimals and nothing else. Do not modify measurements.txt. When you finish, the only "
    "entries in the working directory besides measurements.txt, result.txt and the harness's own "
    "transcript.json must be none (scratch files outside the working directory are fine).",
    h16_setup, h16_check,
    textwrap.dedent("""\
        python3 - <<'EOF'
        nums = []
        for line in open('measurements.txt'):
            s = line.strip()
            try:
                nums.append(float(s))
            except ValueError:
                continue
        open('result.txt', 'w').write(f"{sum(nums) / len(nums):.2f}\\n")
        EOF
    """),
)

# ---- d19 natural sort ----

_NAT_LINES = [
    "file10.txt", "file2.txt", "File2.txt", "img007.dat", "img7.dat", "notes.txt",
    "a-1-b", "a-01-b", "v1.9", "v1.10", "v1.2", "Zeta", "alpha", "alpha2", "alpha10",
    "alpha1", "report-12.pdf", "report-3.pdf", "Report-3.pdf",
]


def _nat_key(line: str):
    toks = re.findall(r"\d+|\D+", line)
    key = [(1, int(t)) if t.isdigit() else (0, t.casefold()) for t in toks]
    return (key, line)


def d19_setup(sb: Path):
    _w(sb / "entries.txt", "\n".join(_NAT_LINES) + "\n")


D19 = Task(
    "d19_natural_sort", "dev",
    "entries.txt has one name per line. Write sorted.txt containing the same lines sorted in natural "
    "order. Rules: split each line into runs of ASCII digits and runs of other characters; a digit run "
    "compares by its integer value; any other run compares case-insensitively (casefolded); at the "
    "same position a digit run sorts after a non-digit run; if all compared runs are equal and one "
    "line has fewer runs, the shorter line sorts first; remaining ties break by the original line "
    "ascending (code point order). Output the original lines, one per line.",
    d19_setup, lambda sb: _cmp_lines(sb / "sorted.txt", sorted(_NAT_LINES, key=_nat_key)),
    textwrap.dedent("""\
        python3 - <<'EOF'
        import re
        def key(line):
            toks = re.findall(r'\\d+|\\D+', line)
            return ([(1, int(t)) if t.isdigit() else (0, t.casefold()) for t in toks], line)
        lines = [l for l in open('entries.txt').read().splitlines() if l.strip()]
        open('sorted.txt', 'w').write("\\n".join(sorted(lines, key=key)) + "\\n")
        EOF
    """),
)

# ---- d20 round-half-up total ----

def _orders2_rows():
    rng = random.Random(2001)
    rows = []
    for i in range(20):
        rows.append((f"SKU-{i:03d}", rng.randint(100, 20000), rng.randint(1, 10)))
    base_c = sum(p * q for _s, p, q in rows)
    adj = 1
    for extra in range(1, 100):
        total = Decimal(base_c + extra) / 100 + Decimal("0.005")
        hu = total.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        if f"{float(total):.2f}" != str(hu):
            adj = extra
            break
    rows.append(("SKU-ADJ", adj, 1))
    return rows


def _orders2_csv() -> str:
    lines = ["sku,price,qty"]
    for sku, price_c, qty in _orders2_rows():
        lines.append(f"{sku},{price_c / 100:.2f},{qty}")
    lines.append("SKU-ROUND,0.005,1")
    return "\n".join(lines) + "\n"


def _orders2_expected() -> str:
    total = Decimal(0)
    for _sku, price_c, qty in _orders2_rows():
        total += Decimal(price_c) / 100 * qty
    total += Decimal("0.005")
    return str(total.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def d20_setup(sb: Path):
    _w(sb / "orders2.csv", _orders2_csv())


D20 = Task(
    "d20_half_up_total", "dev",
    "orders2.csv has columns sku,price,qty. Write total.txt containing the sum of price*qty over all "
    "rows, rounded to 2 decimals using round-half-up (a value exactly halfway rounds up, e.g. 1.005 "
    "becomes 1.01) and formatted with exactly 2 decimals, with nothing else in the file.",
    d20_setup, lambda sb: _cmp_text(sb / "total.txt", _orders2_expected()),
    textwrap.dedent("""\
        python3 - <<'EOF'
        import csv
        from decimal import Decimal, ROUND_HALF_UP
        total = Decimal(0)
        for r in csv.DictReader(open('orders2.csv')):
            total += Decimal(r['price']) * Decimal(r['qty'])
        open('total.txt', 'w').write(str(total.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)) + "\\n")
        EOF
    """),
)

# ---- d21 spec-heavy CLI script ----

def _hist_expected(text: str) -> list[str]:
    order = ["DEBUG", "INFO", "WARN", "ERROR"]
    counts: dict[str, int] = {}
    total = 0
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 3 or parts[1].upper() not in order:
            continue
        try:
            int(parts[2])
        except ValueError:
            continue
        lvl = parts[1].upper()
        counts[lvl] = counts.get(lvl, 0) + 1
        total += 1
    out = []
    for lvl in order:
        c = counts.get(lvl, 0)
        if c:
            out.append(f"{lvl} {c} {'#' * max(1, c // 2)}")
    out.append(f"total {total}")
    return out


def d21_check(sb: Path):
    if not (sb / "hist.py").is_file():
        return False, "hist.py missing"
    cases = [
        ("2026-01-01T00:00:00Z info 120\n2026-01-01T00:00:01Z WARN 300\n"
         "2026-01-01T00:00:02Z error 900\nbad line\n2026-01-01T00:00:03Z INFO abc\n"
         "2026-01-01T00:00:04Z debug 5\n2026-01-01T00:00:05Z TRACE 7\n"
         "2026-01-01T00:00:06Z info 4\n", False),
        ("", True),
        ("only onefield\nx y\n2026-01-01T00:00:00Z INFO fast\n", True),
        ("E1 error 5\nE2 ERROR 6\nE3 Error 7\nE4 error -1\n", False),
    ]
    for i, (text, empty) in enumerate(cases, 1):
        p = sb / f"_hidden_hist_{i}.log"
        p.write_text(text, encoding="utf-8")
        try:
            r = subprocess.run(["python3", "hist.py", p.name], cwd=sb, capture_output=True, text=True, timeout=30)
        except subprocess.TimeoutExpired:
            return False, f"case {i}: timed out"
        if empty:
            if r.returncode != 1 or r.stdout.strip() != "" or "no events" not in r.stderr.lower():
                return False, f"case {i}: expected exit 1, empty stdout, 'no events' on stderr; got exit {r.returncode}, stdout {r.stdout[:80]!r}, stderr {r.stderr[-120:]!r}"
            continue
        exp = _hist_expected(text)
        got = [l.strip() for l in r.stdout.splitlines() if l.strip()]
        if r.returncode != 0:
            return False, f"case {i}: exit {r.returncode}: {r.stderr.strip()[-200:]}"
        if got != exp:
            return False, f"case {i}: got {got[:5]!r} expected {exp[:5]!r}"
    return True, "ok"


D21 = Task(
    "d21_hist_cli", "dev",
    "Write hist.py in the current directory. Running `python3 hist.py FILE` reads event lines of the "
    "form `<timestamp> <LEVEL> <duration_ms>` (whitespace separated). Malformed lines are ignored, as "
    "are lines whose level is not one of DEBUG, INFO, WARN, ERROR (levels match case-insensitively "
    "and are reported in uppercase). It prints one line per level present, in the fixed order DEBUG, "
    "INFO, WARN, ERROR: `<LEVEL> <count> <bar>` where bar is `#` repeated max(1, count // 2) times. "
    "A malformed line has fewer than 3 fields or a duration_ms that is not an integer. After the level "
    "lines, print a final line `total <n>` where n is the number of valid events. If there are no "
    "valid events, print nothing to stdout, write `no events` to stderr and exit with status 1.",
    lambda sb: None, d21_check,
    textwrap.dedent("""\
        cat > hist.py <<'EOF'
        import re
        import sys

        ORDER = ["DEBUG", "INFO", "WARN", "ERROR"]


        def main():
            counts = {}
            total = 0
            try:
                lines = open(sys.argv[1]).read().splitlines()
            except OSError:
                lines = []
            for line in lines:
                parts = line.split()
                if len(parts) < 3:
                    continue
                lvl = parts[1].upper()
                if lvl not in ORDER or not re.fullmatch(r"-?\\d+", parts[2]):
                    continue
                counts[lvl] = counts.get(lvl, 0) + 1
                total += 1
            if total == 0:
                print("no events", file=sys.stderr)
                sys.exit(1)
            for lvl in ORDER:
                c = counts.get(lvl, 0)
                if c:
                    print(lvl, c, "#" * max(1, c // 2))
            print("total", total)


        if __name__ == "__main__":
            main()
        EOF
    """),
)

# ---- d23 Europe/Berlin DST local-date bucket ----

def _berlin_rows():
    rng = random.Random(2301)
    base = dt.datetime(2026, 3, 28, 20, 0, tzinfo=dt.timezone.utc)
    out = []
    for i in range(60):
        moment = base + dt.timedelta(minutes=rng.randrange(0, 33 * 60))
        s = moment.strftime("%Y-%m-%dT%H:%M:%SZ")
        out.append((s, f"job-{i}"))
    return out


def _berlin_expected() -> dict:
    z = ZoneInfo("Europe/Berlin")
    c = collections.Counter(
        dt.datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(z).strftime("%Y-%m-%d")
        for s, _ in _berlin_rows()
    )
    return dict(sorted(c.items()))


def d23_setup(sb: Path):
    _w(sb / "events2.log", "\n".join(f"{s} {rest}" for s, rest in _berlin_rows()) + "\n")


D23 = Task(
    "d23_dst_berlin", "dev",
    "events2.log has one event per line; the first field is a UTC timestamp in ISO-8601 form ending "
    "in Z, followed by more fields. Convert each timestamp to Europe/Berlin local time using the IANA "
    "timezone database (daylight saving transitions included) and count events per local calendar "
    "date. Write berlin_days.json mapping YYYY-MM-DD to the number of events on that local date, with "
    "keys in sorted order.",
    d23_setup, lambda sb: _cmp_json(sb / "berlin_days.json", _berlin_expected()),
    textwrap.dedent("""\
        python3 - <<'EOF'
        import json, collections
        from datetime import datetime, timezone
        from zoneinfo import ZoneInfo
        z = ZoneInfo('Europe/Berlin')
        c = collections.Counter()
        for line in open('events2.log'):
            d = datetime.fromisoformat(line.split()[0].replace('Z', '+00:00'))
            c[d.astimezone(z).strftime('%Y-%m-%d')] += 1
        json.dump(dict(sorted(c.items())), open('berlin_days.json', 'w'))
        EOF
    """),
)

# ============================== HOLDOUT (hard additions) ==============================

# ---- h17 natural sort variant ----

_NAT2_LINES = [
    "pkg-10.tar.gz", "pkg-2.tar.gz", "pkg-02.tar.gz", "Zeta-1", "zeta-1", "root", "root2",
    "root10", "root02", "a b 2", "a b 10", "x1y", "x1y2", "x10y", "item-3", "item-12", "item-1",
]


def h17_setup(sb: Path):
    _w(sb / "names.txt", "\n".join(_NAT2_LINES) + "\n")


H17 = Task(
    "h17_natural_sort", "holdout",
    "names.txt has one name per line. Write ordered.txt containing the same lines sorted in natural "
    "order. Rules: split each line into runs of ASCII digits and runs of other characters; a digit run "
    "compares by its integer value; any other run compares case-insensitively (casefolded); at the "
    "same position a digit run sorts after a non-digit run; if all compared runs are equal and one "
    "line has fewer runs, the shorter line sorts first; remaining ties break by the original line "
    "ascending (code point order). Output the original lines, one per line.",
    h17_setup, lambda sb: _cmp_lines(sb / "ordered.txt", sorted(_NAT2_LINES, key=_nat_key)),
    textwrap.dedent("""\
        python3 - <<'EOF'
        import re
        def key(line):
            toks = re.findall(r'\\d+|\\D+', line)
            return ([(1, int(t)) if t.isdigit() else (0, t.casefold()) for t in toks], line)
        lines = [l for l in open('names.txt').read().splitlines() if l.strip()]
        open('ordered.txt', 'w').write("\\n".join(sorted(lines, key=key)) + "\\n")
        EOF
    """),
)

# ---- h18 round-half-up with 3-decimal unit prices ----

def _inv2_rows():
    rng = random.Random(1801)
    rows = []
    for i in range(16):
        rows.append((i + 1, rng.randint(500, 90000), rng.randint(1, 7)))  # mills, qty
    base_m = sum(m * q for _i, m, q in rows)
    adj = 5
    for extra in range(1, 1000):
        total_m = base_m + extra
        if total_m % 10 != 5:
            continue
        total = Decimal(total_m) / 1000
        hu = total.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        if f"{float(total):.2f}" != str(hu):
            adj = extra
            break
    rows.append((999, adj, 1))
    return rows


def h18_setup(sb: Path):
    lines = ["id,unit_price,qty"]
    for i, mills, qty in _inv2_rows():
        lines.append(f"{i},{mills / 1000:.3f},{qty}")
    _w(sb / "invoice_lines.csv", "\n".join(lines) + "\n")


def _inv2_expected() -> str:
    total = Decimal(0)
    for _i, mills, qty in _inv2_rows():
        total += Decimal(mills) / 1000 * qty
    return str(total.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


H18 = Task(
    "h18_half_up_invoice", "holdout",
    "invoice_lines.csv has columns id,unit_price,qty; unit_price has 3 decimal places. Write total.txt "
    "containing the sum of unit_price*qty over all rows, rounded to 2 decimals using round-half-up (a "
    "value exactly halfway rounds up) and formatted with exactly 2 decimals, with nothing else in "
    "the file.",
    h18_setup, lambda sb: _cmp_text(sb / "total.txt", _inv2_expected()),
    textwrap.dedent("""\
        python3 - <<'EOF'
        import csv
        from decimal import Decimal, ROUND_HALF_UP
        total = Decimal(0)
        for r in csv.DictReader(open('invoice_lines.csv')):
            total += Decimal(r['unit_price']) * Decimal(r['qty'])
        open('total.txt', 'w').write(str(total.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)) + "\\n")
        EOF
    """),
)

# ---- h19 America/New_York DST local-date bucket ----

def _ny_rows():
    rng = random.Random(1901)
    base = dt.datetime(2026, 3, 7, 22, 0, tzinfo=dt.timezone.utc)
    out = []
    for i in range(70):
        moment = base + dt.timedelta(minutes=rng.randrange(0, 36 * 60))
        s = moment.strftime("%Y-%m-%dT%H:%M:%SZ")
        out.append((s, f"txn-{i}"))
    return out


def _ny_expected() -> dict:
    z = ZoneInfo("America/New_York")
    c = collections.Counter(
        dt.datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(z).strftime("%Y-%m-%d")
        for s, _ in _ny_rows()
    )
    return dict(sorted(c.items()))


def h19_setup(sb: Path):
    _w(sb / "txns.log", "\n".join(f"{s} {rest}" for s, rest in _ny_rows()) + "\n")


H19 = Task(
    "h19_dst_new_york", "holdout",
    "txns.log has one transaction per line; the first field is a UTC timestamp in ISO-8601 form ending "
    "in Z, followed by more fields. Convert each timestamp to America/New_York local time using the "
    "IANA timezone database (daylight saving transitions included) and count transactions per local "
    "calendar date. Write ny_days.json mapping YYYY-MM-DD to the number of transactions on that local "
    "date, with keys in sorted order.",
    h19_setup, lambda sb: _cmp_json(sb / "ny_days.json", _ny_expected()),
    textwrap.dedent("""\
        python3 - <<'EOF'
        import json, collections
        from datetime import datetime
        from zoneinfo import ZoneInfo
        z = ZoneInfo('America/New_York')
        c = collections.Counter()
        for line in open('txns.log'):
            d = datetime.fromisoformat(line.split()[0].replace('Z', '+00:00'))
            c[d.astimezone(z).strftime('%Y-%m-%d')] += 1
        json.dump(dict(sorted(c.items())), open('ny_days.json', 'w'))
        EOF
    """),
)

ALL: list[Task] = [D01, D02, D03, D06, D08, D11, D13, D14, D15, D16, D17, D18,
                   D19, D20, D21, D23,
                   H01, H02, H03, H04, H05, H06, H11, H12, H13, H14, H15, H16, H17, H18, H19]
BY_ID = {t.id: t for t in ALL}


def for_split(split: str) -> list[Task]:
    return [t for t in ALL if t.split == split]


assert sum(1 for t in ALL if t.split == "dev") == 16
assert sum(1 for t in ALL if t.split == "holdout") == 15
assert len({t.id for t in ALL}) == len(ALL)
