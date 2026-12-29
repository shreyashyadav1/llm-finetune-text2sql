"""Evaluate base vs. fine-tuned model on data/eval.jsonl.

Usage: python evaluate.py base|finetuned [limit]
Metrics per example: valid SQL (executes), execution match (same result / same final DB state as gold),
normalized exact match, and ROUGE-L of the explanation vs. the reference explanation."""
import json
import sys
import time

import torch
from rouge_score import rouge_scorer
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import ADAPTER_DIR, BASE_MODEL, build_messages, parse_output, score

BATCH = 8
dev = "mps" if torch.backends.mps.is_available() else "cpu"


def load(which):
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16)
    if which == "finetuned":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, ADAPTER_DIR).merge_and_unload()
    return tok, model.to(dev).eval()


@torch.no_grad()
def generate(tok, model, pairs, max_new_tokens=384):
    prompts = [tok.apply_chat_template(build_messages(c, q), tokenize=False, add_generation_prompt=True)
               for c, q in pairs]
    enc = tok(prompts, return_tensors="pt", padding=True).to(dev)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
    return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


if __name__ == "__main__":
    which = sys.argv[1]
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
    rows = [json.loads(l) for l in open("data/eval.jsonl")][:limit]
    tok, model = load(which)
    rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    results, t0 = [], time.time()
    for i in range(0, len(rows), BATCH):
        chunk = rows[i:i + BATCH]
        outs = generate(tok, model, [(r["sql_context"], r["sql_prompt"]) for r in chunk])
        for r, raw in zip(chunk, outs):
            sql, expl = parse_output(raw)
            s = score(r["sql_context"], r["sql"], sql)
            s["rougeL_expl"] = rouge.score(r["sql_explanation"], expl)["rougeL"].fmeasure if expl else 0.0
            s["has_explanation"] = bool(expl)
            results.append({"id": r["id"], "sql_complexity": r["sql_complexity"], "question": r["sql_prompt"],
                            "gold_sql": r["sql"], "pred_sql": sql, "pred_explanation": expl, "raw": raw, **s})
        done = len(results)
        print(f"[{which}] {done}/{len(rows)}  exec_acc so far {sum(x['exec_match'] for x in results) / done:.3f}  "
              f"{(time.time() - t0) / done:.2f}s/ex", flush=True)
    json.dump(results, open(f"outputs/eval_{which}.json", "w"), indent=1)
    n = len(results)
    print({k: round(sum(x[k] for x in results) / n, 4)
           for k in ["valid", "exec_match", "exact_match", "rougeL_expl", "has_explanation"]})
