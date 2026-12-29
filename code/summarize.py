"""Aggregate eval_base.json / eval_finetuned.json / train_log.json into outputs/summary.json."""
import json
import re

base = json.load(open("outputs/eval_base.json"))
ft = json.load(open("outputs/eval_finetuned.json"))
tr = json.load(open("outputs/train_log.json"))
METRICS = ["valid", "exec_match", "exact_match", "rougeL_expl", "has_explanation"]


def agg(rows):
    n = len(rows)
    out = {k: sum(r[k] for r in rows) / n for k in METRICS}
    out["format_ok"] = sum(bool(re.match(r"\s*SQL:", r["raw"])) for r in rows) / n
    out["avg_reply_words"] = sum(len(r["raw"].split()) for r in rows) / n
    out["n"] = n
    return out


order = ["basic SQL", "aggregation", "single join", "subqueries", "window functions", "multiple_joins",
         "set operations", "CTEs"]
by_c = {}
for c in order:
    b = [r for r in base if r["sql_complexity"] == c]
    f = [r for r in ft if r["sql_complexity"] == c]
    if b:
        by_c[c] = {"n": len(b), "base": sum(r["exec_match"] for r in b) / len(b),
                   "finetuned": sum(r["exec_match"] for r in f) / len(f)}

fixed = sum(not b["exec_match"] and f["exec_match"] for b, f in zip(base, ft))
broke = sum(b["exec_match"] and not f["exec_match"] for b, f in zip(base, ft))

# A short, readable example the base model gets wrong and the fine-tuned model gets right.
ex = None
for b, f in zip(base, ft):
    if not b["exec_match"] and f["exec_match"] and len(f["gold_sql"]) < 110 and len(b["pred_sql"]) < 160 \
            and b["sql_complexity"] in ("aggregation", "single join"):
        ex = {"question": f["question"], "base_sql": b["pred_sql"], "base_valid": b["valid"],
              "ft_sql": f["pred_sql"], "ft_explanation": f["pred_explanation"], "gold_sql": f["gold_sql"]}
        break

loss = [x["loss"] for x in tr["log"]]
smooth = [sum(loss[max(0, i - 9):i + 1]) / len(loss[max(0, i - 9):i + 1]) for i in range(len(loss))]
summary = {"base": agg(base), "finetuned": agg(ft), "by_complexity": by_c, "fixed": fixed, "broke": broke,
           "example": ex, "train": {k: v for k, v in tr.items() if k != "log"},
           "loss_curve": {"step": [x["step"] for x in tr["log"]][::5], "loss": [round(v, 4) for v in smooth][::5]},
           "loss_first": smooth[0], "loss_last": smooth[-1]}
json.dump(summary, open("outputs/summary.json", "w"), indent=1)
for k in ["base", "finetuned"]:
    print(k, {m: round(v, 3) for m, v in summary[k].items()})
print("by complexity:", {c: (round(v["base"], 2), round(v["finetuned"], 2), v["n"]) for c, v in by_c.items()})
print(f"fixed={fixed} broke={broke}")
print(json.dumps(ex, indent=1))
