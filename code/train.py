"""LoRA fine-tune Qwen2.5-0.5B-Instruct on Gretel text-to-SQL (SQL + explanation).
Loss is computed only on the assistant reply; prompt tokens are masked with -100."""
import json
import math
import random
import sys
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from common import ADAPTER_DIR, BASE_MODEL, build_messages, target_text

EPOCHS, BATCH, ACCUM, LR, SEED = 1, 2, 4, 2e-4, 7
N_TRAIN = 2500  # of the 5,000 prepared rows; sized for ~1.5 h on an 8 GB M3
MAX_STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else None  # optional: quick smoke test
dev = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(SEED)
random.seed(SEED)

tok = AutoTokenizer.from_pretrained(BASE_MODEL)
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16).to(dev)
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, lora)
for p in model.parameters():  # keep trainable LoRA weights in fp32 for stable updates
    if p.requires_grad:
        p.data = p.data.float()
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)", flush=True)


def encode(r):
    prompt = tok.apply_chat_template(build_messages(r["sql_context"], r["sql_prompt"]), tokenize=False,
                                     add_generation_prompt=True)
    p_ids = tok(prompt)["input_ids"]
    t_ids = tok(target_text(r["sql"], r["sql_explanation"]) + tok.eos_token)["input_ids"]
    return p_ids + t_ids, [-100] * len(p_ids) + t_ids


rows = [json.loads(l) for l in open("data/train.jsonl")][:N_TRAIN]
examples = [encode(r) for r in rows]


def batches():
    idx = list(range(len(examples)))
    random.shuffle(idx)
    # length-bucket within chunks to cut padding waste
    chunks = [sorted(idx[i:i + BATCH * 50], key=lambda j: len(examples[j][0])) for i in range(0, len(idx), BATCH * 50)]
    out = [c[i:i + BATCH] for c in chunks for i in range(0, len(c), BATCH)]
    random.shuffle(out)
    for b in out:
        L = -(-max(len(examples[j][0]) for j in b) // 64) * 64  # pad to a multiple of 64: fewer distinct MPS shapes
        ids = torch.full((len(b), L), tok.pad_token_id)
        lab = torch.full((len(b), L), -100)
        att = torch.zeros((len(b), L), dtype=torch.long)
        for k, j in enumerate(b):
            x, y = examples[j]
            ids[k, :len(x)], lab[k, :len(y)], att[k, :len(x)] = torch.tensor(x), torch.tensor(y), 1
        yield ids.to(dev), lab.to(dev), att.to(dev)


decoder = model.base_model.model.model  # Qwen2Model under the PEFT wrapper
lm_head = model.base_model.model.lm_head


def reply_loss(ids, att, lab):
    """Cross-entropy on the reply tokens only, projecting just those hidden states through the 152k-vocab head
    (full-sequence logits in fp32 were the main memory cost on the 8 GB machine)."""
    h = decoder(input_ids=ids, attention_mask=att).last_hidden_state[:, :-1]
    tgt = lab[:, 1:]
    keep = tgt != -100
    logits = lm_head(h[keep]).float()
    return torch.nn.functional.cross_entropy(logits, tgt[keep])


steps_per_epoch = math.ceil(len(examples) / BATCH / ACCUM)
total_steps = MAX_STEPS or steps_per_epoch * EPOCHS
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
sched = get_cosine_schedule_with_warmup(opt, int(0.05 * total_steps), total_steps)
model.train()
log, step, micro, run_loss, t0 = [], 0, 0, 0.0, time.time()
for epoch in range(EPOCHS):
    for ids, lab, att in batches():
        loss = reply_loss(ids, att, lab) / ACCUM
        loss.backward()
        run_loss += loss.item()
        micro += 1
        if micro % ACCUM:
            continue
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad()
        if dev == "mps":
            torch.mps.empty_cache()
        step += 1
        log.append({"step": step, "loss": run_loss, "lr": sched.get_last_lr()[0]})
        if step % 10 == 0 or step == 1:
            el = time.time() - t0
            print(f"step {step}/{total_steps}  loss {run_loss:.4f}  {el / step:.1f}s/step  eta {(total_steps - step) * el / step / 60:.1f}m", flush=True)
        run_loss = 0.0
        if step >= total_steps:
            break
    if step >= total_steps:
        break

model.save_pretrained(ADAPTER_DIR)
tok.save_pretrained(ADAPTER_DIR)
json.dump({"log": log, "train_examples": len(examples), "epochs": EPOCHS, "batch": BATCH, "accum": ACCUM,
           "lr": LR, "lora_r": 16, "lora_alpha": 32, "trainable_params": trainable, "total_params": total,
           "minutes": (time.time() - t0) / 60}, open("outputs/train_log.json", "w"), indent=1)
print(f"saved adapter to {ADAPTER_DIR}  ({(time.time() - t0) / 60:.1f} min)")
