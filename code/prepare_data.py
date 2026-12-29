"""Build train / eval splits from gretelai/synthetic_text_to_sql.

train: random subset of the train split (prompt+target fit in MAX_TOKENS).
eval : stratified sample of the *test* split whose gold SQL executes in SQLite,
       so execution accuracy is measurable for every example.
"""
import json
import os
import random

from datasets import load_dataset
from transformers import AutoTokenizer

from common import BASE_MODEL, build_messages, gold_executes, target_text

N_TRAIN, N_EVAL, MAX_TOKENS, SEED = 5000, 300, 768, 7
os.makedirs("data", exist_ok=True)
random.seed(SEED)
tok = AutoTokenizer.from_pretrained(BASE_MODEL)
ds = load_dataset("gretelai/synthetic_text_to_sql")
KEEP = ["id", "domain", "sql_complexity", "sql_task_type", "sql_prompt", "sql_context", "sql", "sql_explanation"]


def n_tokens(r):
    p = tok.apply_chat_template(build_messages(r["sql_context"], r["sql_prompt"]), tokenize=False,
                                add_generation_prompt=True)
    return len(tok(p + target_text(r["sql"], r["sql_explanation"]))["input_ids"])


train_idx = random.sample(range(len(ds["train"])), N_TRAIN * 2)
train = []
for i in train_idx:
    r = ds["train"][i]
    if n_tokens(r) <= MAX_TOKENS:
        train.append({k: r[k] for k in KEEP})
    if len(train) == N_TRAIN:
        break

# Stratify eval by complexity, proportional to the test split, keeping only executable gold queries.
test = [r for r in ds["test"] if n_tokens(r) <= MAX_TOKENS and gold_executes(r["sql_context"], r["sql"])]
by_c = {}
for r in test:
    by_c.setdefault(r["sql_complexity"], []).append(r)
evalset = []
for c, rows in by_c.items():
    k = max(3, round(N_EVAL * len(rows) / len(test)))
    evalset += random.sample(rows, min(k, len(rows)))
random.shuffle(evalset)
evalset = [{k: r[k] for k in KEEP} for r in evalset]

for name, rows in [("train", train), ("eval", evalset)]:
    with open(f"data/{name}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
print(f"train={len(train)}  eval={len(evalset)}  (executable test rows: {len(test)}/{len(ds['test'])})")
