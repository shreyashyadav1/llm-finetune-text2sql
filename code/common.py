"""Shared prompt format, output parsing, and SQLite execution scoring."""
import re
import sqlite3

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_DIR = "outputs/lora_adapter"

SYSTEM = ("You are a text-to-SQL assistant. Given a database schema and a question, "
          "write one SQLite-compatible SQL query that answers it, then briefly explain it. "
          "Reply in exactly this format:\nSQL: <query>\nExplanation: <one or two sentences>")


def user_msg(context, question):
    return f"Database schema:\n{context}\n\nQuestion: {question}"


def target_text(sql, explanation):
    return f"SQL: {sql}\nExplanation: {explanation}"


def build_messages(context, question):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_msg(context, question)}]


def parse_output(text):
    """Pull the SQL and explanation out of a model reply (tolerates code fences / missing labels)."""
    text = text.strip()
    expl = ""
    m = re.search(r"Explanation:\s*(.*)", text, re.S | re.I)
    if m:
        expl = m.group(1).strip()
        text = text[:m.start()]
    fence = re.search(r"```(?:sql)?\s*(.*?)```", text, re.S | re.I)
    if fence:
        sql = fence.group(1)
    else:
        lab = list(re.finditer(r"SQL:\s*", text, re.I))
        sql = text[lab[-1].end():] if lab else text
    sql = sql.strip().strip("`").strip()
    return sql, expl


def normalize_sql(sql):
    return re.sub(r"\s+", " ", sql.strip().rstrip(";").lower())


def _run(context, sql):
    """Execute schema+data then the query in a fresh in-memory DB.
    Returns the query's rows, or (for writes/DDL) a snapshot of every table afterwards."""
    con = sqlite3.connect(":memory:")
    try:
        con.executescript(context)
        cur = con.execute(sql) if sql.count(";") <= 1 else con.executescript(sql)
        rows = cur.fetchall() if cur.description else None
        if rows is None:
            con.commit()
            snap = []
            for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"):
                snap.append((t, sorted(map(repr, con.execute(f'SELECT * FROM "{t}"').fetchall()))))
            return ("state", snap)
        return ("rows", sorted(map(repr, rows)))
    finally:
        con.close()


def gold_executes(context, sql):
    try:
        _run(context, sql)
        return True
    except Exception:
        return False


def score(context, gold_sql, pred_sql):
    """Return dict(valid, exec_match, exact_match) for one prediction."""
    out = {"exact_match": normalize_sql(pred_sql) == normalize_sql(gold_sql),
           "valid": False, "exec_match": False}
    try:
        pred = _run(context, pred_sql)
        out["valid"] = True
    except Exception:
        return out
    out["exec_match"] = pred == _run(context, gold_sql)
    return out
