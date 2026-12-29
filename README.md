# LLM fine-tuning: text-to-SQL with explanations

CSYE7380 (Theory & Practical Applications of AI Generative Models, Northeastern University, Fall 2026) LLM fine-tuning assignment. A survey of fine-tuning approaches, then a **LoRA fine-tune of Qwen2.5-0.5B-Instruct** on Gretel's [`synthetic_text_to_sql`](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql): given a database schema and a question, the model answers with `SQL:` and `Explanation:`. Base and fine-tuned models are compared on 301 held-out questions by running their SQL in SQLite.

| Path | What it is |
|---|---|
| `LLM_FineTuning_TextToSQL.pdf` / `.pptx` | Slides |
| `LLM_FineTuning_TextToSQL.ipynb` (+ `.html`) | The report: survey, data, training, before/after results, examples |
| `code/` | Data prep, LoRA training, evaluation, the trained adapter, a Gradio demo app; see `code/README.md` |

## Results (301 held-out questions)

| Metric | Base model | Fine-tuned |
|---|--:|--:|
| Execution match (same result as the reference SQL) | 53.5% | **63.1%** |
| Valid SQL (runs without error) | 85.7% | **89.7%** |
| Exact string match | 20.3% | **31.9%** |
| Explanation ROUGE-L | 0.22 | **0.54** |
| Follows the `SQL:` / `Explanation:` format | 29.6% | **100%** |

The biggest gain is on aggregation questions (36.9% → 58.5% execution match). Training used 2,500 examples on an 8 GB Apple M3 laptop.

## Run it

```bash
cd code
python3 -m venv .venv && .venv/bin/pip install torch transformers peft datasets accelerate gradio rouge-score matplotlib pandas
.venv/bin/python app.py     # demo with the included adapter: http://127.0.0.1:7860
```

Retraining and evaluation steps are in `code/README.md`.
