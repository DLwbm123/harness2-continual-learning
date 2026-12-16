"""Local read-only SQLite execution with bounded resources. No reference labels here."""

from pathlib import Path
import sqlite3, re, time
from functools import lru_cache

DATA = Path("trial262")


def open_db(task):
    assert re.fullmatch("[a-z0-9_]+", task)
    location = DATA / "db" / (task + ".sqlite")
    con = sqlite3.connect(f"file:{location}?mode=ro&immutable=1", uri=True)
    con.execute("PRAGMA query_only=ON")
    con.execute("PRAGMA trusted_schema=OFF")
    con.execute("PRAGMA temp_store=MEMORY")
    con.execute("PRAGMA cache_size=-8192")
    return con


@lru_cache(maxsize=12)
def schema(task):
    con = open_db(task)
    try:
        tables = con.execute(
            "SELECT name FROM sqlite_schema WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        lines = []
        for (table,) in tables:
            q = '"' + table.replace('"', '""') + '"'
            cols = con.execute(f"PRAGMA table_info({q})").fetchall()
            fks = con.execute(f"PRAGMA foreign_key_list({q})").fetchall()
            fields = [
                f"{name} {dtype}" + (" PK" if pk else "")
                for _, name, dtype, non, default, pk in cols
            ]
            refs = [f"{local} -> {target}.{remote}" for _, _, target, local, remote, *rest in fks]
            lines.append(
                f"{table} ({', '.join(fields)})" + (" FK " + ", ".join(refs) if refs else "")
            )
        return "\n".join(lines)
    finally:
        con.close()


FUNCS = set(
    "count avg sum total max min abs cast ceil ceiling floor coalesce ifnull nullif lower upper trim ltrim rtrim length substr substring instr replace round strftime date time datetime julianday unixepoch printf format group_concat distinct like glob hex typeof unicode char rank dense_rank row_number lead lag first_value last_value ntile percent_rank cume_dist nth_value pow power sqrt log log10 exp sign iif".split()
)


def authorize(action, p1, p2, db, src):
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_RECURSIVE):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and (p2 or "").lower() in FUNCS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def execute(task, stmt, duration=4.0, max_rows=50000):
    if len(stmt) > 8000 or not re.match(r"(?is)^\s*(select|with)\b", stmt):
        return "expected one SELECT or WITH statement", None
    con = open_db(task)
    try:
        con.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1000000)
        con.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, 12000)
        con.setlimit(sqlite3.SQLITE_LIMIT_COLUMN, 256)
        con.setlimit(sqlite3.SQLITE_LIMIT_COMPOUND_SELECT, 12)
        con.setlimit(sqlite3.SQLITE_LIMIT_EXPR_DEPTH, 70)
        con.setlimit(sqlite3.SQLITE_LIMIT_LIKE_PATTERN_LENGTH, 1024)
        con.set_authorizer(authorize)
        deadline = time.monotonic() + duration
        calls = [0]

        def stop():
            calls[0] += 1
            return int(time.monotonic() > deadline or calls[0] > 12000)

        con.set_progress_handler(stop, 10000)
        rows = set()
        count = 0
        size = 0
        for row in con.execute(stmt):
            count += 1
            size += sum(len(x) if isinstance(x, (bytes, str)) else 16 for x in row)
            if count > max_rows or size > 24000000:
                return "result budget exceeded", None
            rows.add(row)
        feedback = (
            "no rows"
            if not rows
            else ("only nulls" if all(all(v is None for v in row) for row in rows) else "has rows")
        )
        return feedback, rows
    except (sqlite3.Error, OverflowError, ValueError) as e:
        return str(e).replace("\n", " ")[:180], None
    finally:
        con.close()


def extract(text):
    src = (
        text.strip()
        .replace(chr(96) * 3 + "sqlite", "")
        .replace(chr(96) * 3 + "sql", "")
        .replace(chr(96) * 3 + "SQL", "")
    )
    found = re.search(r"(?is)\b(SELECT|WITH)\b", src)
    if found:
        src = src[found.start() :]
    return src.split(chr(96) * 3)[0].strip()


def question(task, row):
    return (
        "Write a single read-only SQLite query answering the question. Use the provided schema and evidence, "
        "select only the requested columns, and use the correct join keys. "
        "Return just the SQL, without Markdown or explanation.\nSchema:\n"
        + schema(task)
        + "\nQuestion: "
        + row["q"]
        + "\nEvidence: "
        + row["hint"]
        + "\nSQL:"
    )


def revision(q, draft, feedback, notes=""):
    return (
        q.rsplit("SQL:", 1)[0]
        + "Candidate:\n"
        + draft
        + "\nSQLite feedback: "
        + feedback
        + ("\nTraining examples from earlier queries (may differ):\n" + notes if notes else "")
        + "\nCheck the requested fields, filter, joins, grouping and ties. Empty results may be correct. "
        "Return the best single SQLite query. Keep the candidate when it is already appropriate.\nSQL:"
    )
