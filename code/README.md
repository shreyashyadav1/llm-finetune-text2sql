# LLM fine-tuning: text-to-SQL with explanations

LoRA fine-tune of **Qwen2.5-0.5B-Instruct** on Gretel's [`synthetic_text_to_sql`](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql).
Given a database schema (`CREATE TABLE` + `INSERT`) and a natural-language question, the model replies with
`SQL: ...` and `Explanation: ...`. Base and fine-tuned models are compared on held-out test questions by
executing their SQL in SQLite.

| File | What it does |
|---|---|
| `common.py` | prompt format, reply parsing, SQLite execution scoring |
| `prepare_data.py` | builds `data/train.jsonl` (5,000 rows, 2,500 used) and `data/eval.jsonl` (301 test rows stratified by complexity, gold SQL executes in SQLite) |
| `train.py` | LoRA (r=16, α=32, all attention + MLP projections), loss on the reply tokens only; saves `outputs/lora_adapter/` (included: the trained adapter, so `app.py` and `evaluate.py finetuned` run without retraining) |
| `evaluate.py base\|finetuned` | greedy generation on the eval set → `outputs/eval_*.json` |
| `summarize.py` | metrics, per-complexity breakdown, example → `outputs/summary.json` |
| `LLM_FineTuning_TextToSQL.ipynb` | the report: survey, data, training, before/after results, examples, live model demo (built by `build_notebook.py`) |
| `app.py` | Gradio interface: schema + question → SQL, explanation, result on your data, optional base-model side by side |
| `slides/build_deck.js` | builds the 5-slide deck from `outputs/summary.json` |

```bash
python3.13 -m venv .venv && .venv/bin/pip install torch transformers peft datasets accelerate gradio rouge-score matplotlib pandas
.venv/bin/python prepare_data.py
./run_all.sh                # train + evaluate both models + summarize (~2 h on an 8 GB Apple M3)
.venv/bin/python app.py     # http://127.0.0.1:7860
.venv/bin/pip install nbformat nbconvert ipykernel && .venv/bin/python build_notebook.py && .venv/bin/jupyter nbconvert --to notebook --execute --inplace LLM_FineTuning_TextToSQL.ipynb
NODE_PATH=../cifar10-cnn-study/slides/node_modules node slides/build_deck.js
```

**Metrics.** *Execution match*: the predicted query returns the same rows as the gold query (order-insensitive), or for
INSERT/UPDATE/DELETE/DDL leaves every table in the same state. *Valid*: the query runs. *Exact match*: whitespace/case-normalized
string equality. *Explanation ROUGE-L* vs. the reference explanation. Gold SQL is one valid answer among several, so execution
match is a lower bound.
