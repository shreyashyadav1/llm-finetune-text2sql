"""Builds LLM_FineTuning_TextToSQL.ipynb (the report). Numbers in the text come from outputs/summary.json.
Training and full evaluation are done by run_all.sh; the notebook loads their outputs and runs the model live.
Run: .venv/bin/python build_notebook.py && .venv/bin/jupyter nbconvert --to notebook --execute --inplace LLM_FineTuning_TextToSQL.ipynb"""
import json

import nbformat as nbf

S = json.load(open("outputs/summary.json"))
B, F, T = S["base"], S["finetuned"], S["train"]
p = lambda x: f"{100 * x:.1f}%"
nb = nbf.v4.new_notebook()
md = lambda t: nb.cells.append(nbf.v4.new_markdown_cell(t.strip()))
code = lambda t: nb.cells.append(nbf.v4.new_code_cell(t.strip()))

md(f"""
# Fine-Tuning an LLM for Text-to-SQL with Explanations

**Shreyash Yadav** · CSYE7380 20134 Theory & Prac App AI Gen Model SEC 08 Fall 2026 [VTL-1-OL]

**Task.** Fine-tune an LLM on Gretel's [`synthetic_text_to_sql`](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql)
so that, given a database schema and a natural-language question, it writes a SQL query **and explains it**. Compare the model before
and after fine-tuning, and build a simple interface to query it.

**Summary.** Qwen2.5-0.5B-Instruct + LoRA ({100 * T['trainable_params'] / T['total_params']:.2f}% of weights trained,
{T['train_examples']:,} examples, {T['minutes']:.0f} min on an 8 GB Apple M3). On {B['n']} held-out test questions, the share of
queries that return the correct result rose from **{p(B['exec_match'])} to {p(F['exec_match'])}**, and the reply format
(SQL + explanation) went from {p(B['format_ok'])} to {p(F['format_ok'])}.

| Step | Script |
|---|---|
| Build train / eval splits | `prepare_data.py` |
| LoRA fine-tuning | `train.py` |
| Evaluate base and fine-tuned models | `evaluate.py base`, `evaluate.py finetuned` |
| Aggregate metrics | `summarize.py` (all four run by `run_all.sh`) |
| Interface | `app.py` (Gradio) |
""")

md("""
## Part 1 — Survey: major approaches to LLM fine-tuning

Fine-tuning adapts a pretrained model by choosing **what to train** (all weights or a few) and **what signal it learns from**
(labelled answers or preferences). Pipeline: pretraining (next-token prediction on web text) → supervised fine-tuning on
(prompt, answer) pairs → preference alignment.

| Family | Idea | Examples | Trade-off |
|---|---|---|---|
| **Full fine-tuning** | update every weight | instruction tuning (FLAN, T0, InstructGPT SFT); continued pretraining on domain text | best ceiling; optimizer state ≈ 3–4× model size, one full copy per task |
| **Parameter-efficient (PEFT)** | freeze the base, train < 2% of weights | Adapters; prefix / prompt tuning (soft tokens); **LoRA** (ΔW = B·A low-rank update); QLoRA (LoRA on a 4-bit base); DoRA | fits on one GPU, tiny per-task files, LoRA merges back with zero added latency |
| **Alignment from feedback** | learn from preferences or rewards | RLHF with PPO; DPO / ORPO / KTO (no reward model); RL with verifiable rewards (GRPO on math/code) | shapes tone, safety, helpfulness; needs preference data or a checkable reward |

**When to use which:** a new format or skill with labelled pairs → SFT, usually LoRA/QLoRA; new knowledge → continued
pretraining or retrieval (RAG); tone and safety → DPO/RLHF. **This project uses LoRA SFT.**

*References:* Houlsby et al. 2019 (Adapters, arXiv:1902.00751) · Li & Liang 2021 (Prefix-Tuning, 2101.00190) ·
Lester et al. 2021 (Prompt Tuning, 2104.08691) · Hu et al. 2021 (LoRA, 2106.09685) · Wei et al. 2021 (FLAN, 2109.01652) ·
Ouyang et al. 2022 (InstructGPT, 2203.02155) · Dettmers et al. 2023 (QLoRA, 2305.14314) · Rafailov et al. 2023 (DPO, 2305.18290) ·
Liu et al. 2024 (DoRA, 2402.09353) · Shao et al. 2024 (DeepSeekMath / GRPO, 2402.03300) · Gururangan et al. 2020 (2004.10964).
""")

md("## Part 2 — Fine-tuning for text-to-SQL\n\n### Setup")
code("""
import json, collections, warnings
warnings.filterwarnings("ignore", message="IProgress not found")  # tqdm notice, not an error
import pandas as pd
import matplotlib.pyplot as plt
from common import BASE_MODEL, build_messages, target_text

train = [json.loads(l) for l in open("data/train.jsonl")][:2500]   # train.py uses the first 2,500 rows
evalset = [json.loads(l) for l in open("data/eval.jsonl")]
summary = json.load(open("outputs/summary.json"))
log = json.load(open("outputs/train_log.json"))
base = json.load(open("outputs/eval_base.json"))
ft = json.load(open("outputs/eval_finetuned.json"))
print(f"train rows: {len(train):,}   eval rows: {len(evalset)}   base model: {BASE_MODEL}")
""")

md("""
### Dataset

Each Gretel row has a `sql_context` (`CREATE TABLE` + `INSERT` statements), a question (`sql_prompt`), the gold `sql`, and a
`sql_explanation`. **Training rows** are a random sample of the train split that fit in 768 tokens. **Evaluation rows** come from the
separate *test* split, stratified by query complexity, and keep only questions whose gold SQL executes in SQLite, so every answer can
be checked by running it.
""")
code("""
dist = pd.DataFrame({
    "train": collections.Counter(r["sql_complexity"] for r in train),
    "eval": collections.Counter(r["sql_complexity"] for r in evalset)}).fillna(0).astype(int)
dist.sort_values("train", ascending=False)
""")
code("""
ex = train[0]
for k in ["sql_prompt", "sql_context", "sql", "sql_explanation"]:
    print(f"{k}:\\n  {ex[k]}\\n")
""")

md("""
### Prompt and target format

Both models get the same chat prompt: a system message fixing the reply format, then the schema and the question. During training the
loss is computed **only on the assistant reply** (prompt tokens are masked), so the model learns to answer rather than to copy schemas.
""")
code("""
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(BASE_MODEL)
prompt = tok.apply_chat_template(build_messages(ex["sql_context"], ex["sql_prompt"]), tokenize=False, add_generation_prompt=True)
print(prompt + target_text(ex["sql"], ex["sql_explanation"]))
""")

md(f"""
### Model and LoRA training

* **Base model:** Qwen2.5-0.5B-Instruct (494M parameters), chosen to train locally on an 8 GB Apple M3 (MPS).
* **LoRA:** rank r = {T['lora_r']}, α = {T['lora_alpha']}, dropout 0.05, on all attention (q, k, v, o) and MLP (gate, up, down)
  projections → {T['trainable_params']:,} trainable parameters.
* **Training:** {T['epochs']} epoch over {T['train_examples']:,} examples, effective batch {T['batch'] * T['accum']}
  ({T['batch']} × {T['accum']} gradient accumulation), AdamW lr {T['lr']}, cosine schedule with 5% warm-up, gradient clipping 1.0,
  bf16 base weights with fp32 adapter weights, gradient checkpointing.
* **Memory fix:** the loss projects only the reply positions through the 152k-token vocabulary head. Full-sequence fp32 logits were the
  main memory cost and pushed the 8 GB machine into swap.
""")
code("""
cfg = {k: v for k, v in log.items() if k != "log"}
print(json.dumps(cfg, indent=1))
steps = [x["step"] for x in log["log"]]; loss = [x["loss"] for x in log["log"]]
smooth = pd.Series(loss).rolling(10, min_periods=1).mean()
plt.figure(figsize=(8, 3.2))
plt.plot(steps, loss, color="#2A9D8F", alpha=0.25, label="per step")
plt.plot(steps, smooth, color="#2A9D8F", lw=2, label="10-step mean")
plt.xlabel("optimizer step"); plt.ylabel("cross-entropy on reply tokens"); plt.title("Training loss")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout(); plt.show()
""")
md("*Figure 1. Training loss on the reply tokens over 313 optimizer steps (faint: per step; solid: 10-step mean).*")
_L = [x["loss"] for x in json.load(open("outputs/train_log.json"))["log"]]
_sm = [sum(_L[max(0, i - 9):i + 1]) / len(_L[max(0, i - 9):i + 1]) for i in range(len(_L))]
md(f"""
The smoothed loss peaks at about {max(_sm[:30]):.2f} during warm-up, then settles to about {S['loss_last']:.2f} by the end. The starting point is already low because the
instruct model writes plausible SQL out of the box; most of what it learns is the dataset's answer style (short answers without
preambles, the dataset's choice of columns and aggregates, and its explanation template) rather than SQL itself.
""")

md("""
### Evaluation method

Each of the 301 held-out questions is answered by both models with greedy decoding (max 384 new tokens) from the identical prompt.
The SQL is pulled out of the reply (tolerating markdown fences and preambles the base model often adds) and scored:

* **Execution match (main metric):** load the schema and rows into a fresh in-memory SQLite DB and run both queries. Correct if they
  return the same rows (order-insensitive), or, for INSERT / UPDATE / DELETE / DDL, leave every table in the same state.
* **Runs in SQLite:** the predicted query executes without error.
* **Exact match:** whitespace- and case-normalized string equality with the gold SQL.
* **Explanation ROUGE-L:** overlap of the generated explanation with the reference explanation.
* **Format:** the reply starts with `SQL:` and contains an `Explanation:`.
""")

md("### Results: before vs after fine-tuning")
code("""
names = {"exec_match": "Execution match", "valid": "Runs in SQLite", "exact_match": "Exact SQL match",
         "format_ok": "Follows SQL/Explanation format", "has_explanation": "Has an explanation",
         "rougeL_expl": "Explanation ROUGE-L", "avg_reply_words": "Avg reply length (words)"}
tbl = pd.DataFrame({"Base": summary["base"], "Fine-tuned": summary["finetuned"]}).loc[list(names)].rename(index=names)
tbl["Change"] = tbl["Fine-tuned"] - tbl["Base"]
tbl.style.format("{:.3f}")
""")
code("""
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
keys = ["exec_match", "valid", "exact_match", "format_ok", "rougeL_expl"]
df = pd.DataFrame({"Base": [summary["base"][k] * 100 for k in keys],
                   "Fine-tuned": [summary["finetuned"][k] * 100 for k in keys]}, index=[names[k] for k in keys])
df.plot.barh(ax=ax[0], color=["#8A8FA3", "#2A9D8F"], width=0.75); ax[0].invert_yaxis()
ax[0].set_title("Overall (%, ROUGE-L × 100)"); ax[0].set_xlim(0, 115)
for c in ax[0].containers: ax[0].bar_label(c, fmt="%.1f", fontsize=8, padding=2)
bc = summary["by_complexity"]
dc = pd.DataFrame({"Base": [v["base"] * 100 for v in bc.values()], "Fine-tuned": [v["finetuned"] * 100 for v in bc.values()]},
                  index=[f"{k} (n={v['n']})" for k, v in bc.items()])
dc.plot.barh(ax=ax[1], color=["#8A8FA3", "#2A9D8F"], width=0.75, legend=False); ax[1].invert_yaxis()
ax[1].set_title("Execution match by query type (%)"); ax[1].set_xlim(0, 100)
for c in ax[1].containers: ax[1].bar_label(c, fmt="%.0f", fontsize=8, padding=2)
plt.tight_layout(); plt.show()
""")
md("*Figure 2. Left: base vs fine-tuned on every metric. Right: execution match split by query type (n = questions in each group).*")
bc = S["by_complexity"]
md(f"""
**Fine-tuning raised execution accuracy by {100 * (F['exec_match'] - B['exec_match']):.1f} points
({p(B['exec_match'])} → {p(F['exec_match'])}).** It fixed {S['fixed']} questions and broke {S['broke']}.

* **Format and explanations were learned completely.** Only {p(B['format_ok'])} of base replies follow the requested format; the
  base model often adds a preamble, markdown fences, or skips the explanation ({p(B['has_explanation'])} have one). After fine-tuning,
  {p(F['format_ok'])} follow it, and replies shrink from {B['avg_reply_words']:.0f} to {F['avg_reply_words']:.0f} words.
  Explanation ROUGE-L more than doubles ({B['rougeL_expl']:.2f} → {F['rougeL_expl']:.2f}), since the model adopts the dataset's
  explanation style.
* **Fewer broken queries:** {round((1 - B['valid']) * B['n'])} → {round((1 - F['valid']) * F['n'])} fail to run in SQLite.
* **Biggest gain on aggregation** ({p(bc['aggregation']['base'])} → {p(bc['aggregation']['finetuned'])}): the base model often picks
  the wrong aggregate (e.g. `COUNT` instead of `SUM` of a column that already holds counts).
* **Still weak on harder queries:** single joins {p(bc['single join']['base'])} → {p(bc['single join']['finetuned'])}, window
  functions {p(bc['window functions']['base'])} → {p(bc['window functions']['finetuned'])}. With 0.5B parameters and 2,500 examples,
  multi-step query structure is where capacity runs out. Groups with fewer than 10 questions are too small to read much into.
* **Exact match rose** {p(B['exact_match'])} → {p(F['exact_match'])}; it stays far below execution match because equivalent SQL can
  be written many ways.

*Caveat:* the gold SQL is one valid answer. Some "misses" are reasonable alternatives (selecting extra columns, or INSERTs with
invented values), so execution match is a lower bound for both models.
""")

md("### Examples: fixed and broken by fine-tuning")
code("""
def show(b, f):
    print("Q:", f["question"]); print("gold      :", f["gold_sql"])
    print("base      :", " ".join(b["pred_sql"].split()), "  [correct]" if b["exec_match"] else "  [wrong]")
    print("fine-tuned:", " ".join(f["pred_sql"].split()), "  [correct]" if f["exec_match"] else "  [wrong]")
    print("explanation:", f["pred_explanation"][:300]); print("-" * 100)

fixed = [(b, f) for b, f in zip(base, ft) if f["exec_match"] and not b["exec_match"]]
broke = [(b, f) for b, f in zip(base, ft) if b["exec_match"] and not f["exec_match"]]
print(f"fixed: {len(fixed)}   broke: {len(broke)}\\n")
for b, f in fixed[:3]: show(b, f)
print("\\nBroken by fine-tuning:\\n")
for b, f in broke[:2]: show(b, f)
""")

md("""
## Using the fine-tuned model

The LoRA adapter (`outputs/lora_adapter/`, 45 MB) loads on top of the base model. The cell below asks both versions the same new
question on a schema that is **not** in the dataset, and runs each query on the data.
""")
code("""
import sqlite3, torch
from peft import PeftModel
from transformers import AutoModelForCausalLM
from common import ADAPTER_DIR, parse_output

dev = "mps" if torch.backends.mps.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(BASE_MODEL, padding_side="left")
model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16), ADAPTER_DIR).to(dev).eval()

@torch.no_grad()
def ask(schema, question, finetuned=True):
    p = tok.apply_chat_template(build_messages(schema, question), tokenize=False, add_generation_prompt=True)
    enc = tok(p, return_tensors="pt").to(dev)
    if finetuned:
        out = model.generate(**enc, max_new_tokens=384, do_sample=False)
    else:
        with model.disable_adapter():
            out = model.generate(**enc, max_new_tokens=384, do_sample=False)
    return parse_output(tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))

def run(schema, sql):
    con = sqlite3.connect(":memory:"); con.executescript(schema)
    try: return con.execute(sql).fetchall()
    except Exception as e: return f"SQLite error: {e}"

schema = \"\"\"CREATE TABLE patients (id INT, name TEXT, age INT, state TEXT);
CREATE TABLE claims (claim_id INT, patient_id INT, amount FLOAT, status TEXT, claim_date DATE);
INSERT INTO patients VALUES (1, 'Ana', 34, 'MA'), (2, 'Ben', 61, 'NY'), (3, 'Chloe', 47, 'MA');
INSERT INTO claims VALUES (10, 1, 1200.0, 'approved', '2024-02-01'), (11, 1, 300.0, 'denied', '2024-03-12'),
  (12, 2, 5400.0, 'approved', '2024-03-20'), (13, 3, 800.0, 'approved', '2024-04-02');\"\"\"
question = "Which state has the highest total approved claim amount?"
for label, flag in [("FINE-TUNED", True), ("BASE", False)]:
    sql, expl = ask(schema, question, flag)
    print(f"{label}\\nSQL: {sql}\\nExplanation: {expl}\\nResult: {run(schema, sql)}\\n")
""")
md("""
The correct answer is NY (5,400 vs MA's 1,200 + 800 = 2,000). The fine-tuned model joins `claims` to `patients` to get the state;
the base model assumes `claims` has a `state` column, so its query fails.

## Interface

`app.py` wraps the same model in a Gradio web app: paste a schema (with `INSERT` rows to see results) and a question, and it shows the
fine-tuned model's SQL, explanation and the query result on your data, optionally side by side with the base model.

```bash
.venv/bin/python app.py      # then open http://127.0.0.1:7860
```

![Gradio interface](slides/img/app.png)

## Conclusions

* LoRA on **{pct_w} of the weights**, trained for {mins} minutes on a laptop, improved execution accuracy by {gain} points and made the
  output format fully reliable.
* The biggest effect of supervised fine-tuning here is **behavioural**: following the requested format, answering without preambles, and the
  dataset's explanation style. Harder reasoning (joins, window functions) improves only a little at this model size.
* **Next steps:** a larger base (1.5–7B with QLoRA), the full 100k training rows, and RL with execution feedback as the reward
  (the SQLite checker above is already a verifiable reward).
""".replace("{pct_w}", f"{100 * T['trainable_params'] / T['total_params']:.2f}%").replace("{mins}", f"{T['minutes']:.0f}")
   .replace("{gain}", f"{100 * (F['exec_match'] - B['exec_match']):.1f}"))

nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "LLM_FineTuning_TextToSQL.ipynb")
print("wrote LLM_FineTuning_TextToSQL.ipynb")
