"""Gradio interface: paste a schema + question, get SQL + explanation from the fine-tuned model,
optionally side by side with the base model, and run the generated SQL against the schema's data.
Run: .venv/bin/python app.py   ->  http://127.0.0.1:7860"""
import os
import sqlite3

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # adapter path is relative to this folder

import gradio as gr
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import ADAPTER_DIR, BASE_MODEL, build_messages, parse_output

dev = "mps" if torch.backends.mps.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(BASE_MODEL, padding_side="left")
base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16)
# One copy of the weights; the LoRA adapter is switched off to get base-model behaviour.
model = PeftModel.from_pretrained(base, ADAPTER_DIR).to(dev).eval()

EXAMPLE_SCHEMA = """CREATE TABLE patients (id INT, name TEXT, age INT, state TEXT);
CREATE TABLE claims (claim_id INT, patient_id INT, amount FLOAT, status TEXT, claim_date DATE);
INSERT INTO patients VALUES (1, 'Ana', 34, 'MA'), (2, 'Ben', 61, 'NY'), (3, 'Chloe', 47, 'MA');
INSERT INTO claims VALUES (10, 1, 1200.0, 'approved', '2024-02-01'), (11, 1, 300.0, 'denied', '2024-03-12'),
  (12, 2, 5400.0, 'approved', '2024-03-20'), (13, 3, 800.0, 'approved', '2024-04-02');"""
EXAMPLE_Q = "Which state has the highest total approved claim amount?"


@torch.no_grad()
def generate(schema, question, use_adapter):
    prompt = tok.apply_chat_template(build_messages(schema, question), tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt").to(dev)
    if use_adapter:
        out = model.generate(**enc, max_new_tokens=384, do_sample=False)
    else:
        with model.disable_adapter():
            out = model.generate(**enc, max_new_tokens=384, do_sample=False)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def execute(schema, sql):
    con = sqlite3.connect(":memory:")
    try:
        con.executescript(schema)
        cur = con.execute(sql)
        if cur.description is None:
            con.commit()
            return f"OK ({cur.rowcount} row(s) affected)"
        cols = [d[0] for d in cur.description]
        rows = cur.fetchmany(20)
        lines = [" | ".join(cols), "-" * 40] + [" | ".join(map(str, r)) for r in rows]
        return "\n".join(lines) if rows else " | ".join(cols) + "\n(no rows)"
    except Exception as e:
        return f"SQLite error: {e}"
    finally:
        con.close()


def answer(schema, question, compare):
    sql, expl = parse_output(generate(schema, question, True))
    res = execute(schema, sql)
    if not compare:
        return sql, expl, res, "", "", ""
    b_sql, b_expl = parse_output(generate(schema, question, False))
    return sql, expl, res, b_sql, b_expl, execute(schema, b_sql)


with gr.Blocks(title="Text-to-SQL (fine-tuned Qwen2.5-0.5B)") as demo:
    gr.Markdown("## Text-to-SQL with explanations\nQwen2.5-0.5B-Instruct + LoRA, fine-tuned on Gretel synthetic_text_to_sql. "
                "Include `INSERT` rows in the schema to see the query's result.")
    with gr.Row(equal_height=False):
        schema = gr.Textbox(label="Database schema (CREATE TABLE / INSERT)", value=EXAMPLE_SCHEMA, lines=6)
        with gr.Column():
            question = gr.Textbox(label="Question", value=EXAMPLE_Q, lines=2)
            compare = gr.Checkbox(label="Also show the base model (before fine-tuning)", value=True)
            btn = gr.Button("Generate SQL", variant="primary")
    with gr.Row(equal_height=False):
        with gr.Column():
            gr.Markdown("### Fine-tuned")
            ft_sql = gr.Textbox(label="SQL", lines=4, elem_classes="sql")
            ft_expl = gr.Textbox(label="Explanation", lines=2)
            ft_res = gr.Textbox(label="Result on your data", lines=3)
        with gr.Column():
            gr.Markdown("### Base model")
            b_sql = gr.Textbox(label="SQL", lines=4, elem_classes="sql")
            b_expl = gr.Textbox(label="Explanation", lines=2)
            b_res = gr.Textbox(label="Result on your data", lines=3)
    btn.click(answer, [schema, question, compare], [ft_sql, ft_expl, ft_res, b_sql, b_expl, b_res])

if __name__ == "__main__":
    demo.launch(css=".sql textarea { font-family: ui-monospace, Menlo, monospace; font-size: 13px; }")
