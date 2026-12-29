#!/bin/zsh
# Train, evaluate both models, summarize. ~2 h on an 8 GB M3.
set -e
cd "$(dirname "$0")"
echo "START $(date +%T)"
.venv/bin/python -u train.py > train.log 2>&1
echo "TRAINED $(date +%T)"
.venv/bin/python -u evaluate.py base > eval_base.log 2>&1
echo "EVAL_BASE $(date +%T)"
.venv/bin/python -u evaluate.py finetuned > eval_ft.log 2>&1
echo "EVAL_FT $(date +%T)"
.venv/bin/python summarize.py
echo "DONE $(date +%T)"
