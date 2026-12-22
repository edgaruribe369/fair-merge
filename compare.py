# Copyright 2026 Edgar Uribe
# SPDX-License-Identifier: Apache-2.0
"""Which way of merging stays closest to the true fine-tune?

  python compare.py BASE ADAPTER [--texts FILE] [--n 16] [--length 192] [--device cpu]

BASE and ADAPTER: folders or names on the Hugging Face Hub (plain LoRA adapters). The truth is original + LoRA in 32 bits. Every other version stores the
sum in bf16 or fp16, and all of them run in 32-bit arithmetic, so the only difference is how the sum was rounded.
"distance" is the KL divergence from the true fine-tune, per token. "training that shows" is the share of the change in the model's predictions that arrives.
Without --texts it reads the documentation of your own Python, so you don't need any data. Needs torch, transformers, safetensors, huggingface_hub."""
import argparse, importlib, inspect, os, torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from fair_merge import lora, merge

a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
a.add_argument("base"); a.add_argument("adapter"); a.add_argument("--texts"); a.add_argument("--n", type=int, default=16); a.add_argument("--length", type=int, default=192); a.add_argument("--device", default="cpu"); a = a.parse_args()
folder = lambda r: r if os.path.isdir(r) else snapshot_download(r, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"])
base = folder(a.base); tok = AutoTokenizer.from_pretrained(base); model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32).to(a.device).eval()
if a.texts: text = open(a.texts).read()
else: text = "\n\n".join(inspect.getdoc(getattr(importlib.import_module(m), n)) or "" for m in ("argparse", "collections", "datetime", "decimal", "email", "fractions", "functools", "itertools", "json", "logging", "random", "re", "statistics", "string", "subprocess", "textwrap", "threading", "typing", "unittest", "urllib.parse") for n in ["__doc__"] + sorted(dir(importlib.import_module(m))) if n == "__doc__" or callable(getattr(importlib.import_module(m), n)))
ids = tok(text, add_special_tokens=False)["input_ids"]; step = max(a.length, (len(ids) - a.length) // a.n); X = torch.tensor([ids[i:i + a.length] for i in range(0, len(ids) - a.length, step)][:a.n], device=a.device)
P = dict(model.named_parameters()); change = lora(folder(a.adapter)); g = {k: P[k].detach().clone().cpu() for k in change}; torch.manual_seed(0)

@torch.no_grad()
def say(rule, dtype=None):
    for k in g:
        L = change[k](g[k]); w = g[k] if rule == "original" else g[k] + L if rule == "truth" else merge(g[k], L, rule, dtype).float(); P[k].copy_(w.to(a.device))
    return torch.cat([model(x[None]).logits[0].log_softmax(-1).cpu() for x in X])

o, t = say("original"), say("truth"); p = t.exp(); center = lambda d: d - (p * d).sum(-1, keepdim=True); full = center(t - o)
print(f"{len(g)} matrices, {len(X)} pieces of text with {a.length} tokens\n{'':22}{'distance':>12}{'training that shows':>22}")
for name, rule, dtype in (("original", "original", None), ("bf16, usual merge", "nearest", "bf16"), ("bf16, random rounding", "random", "bf16"), ("bf16, fair merge", "fair", "bf16"), ("fp16, usual merge", "nearest", "fp16"), ("fp16, fair merge", "fair", "fp16")):
    v = say(rule, dtype); print(f"{name:22}{float((p * (t - v)).sum(-1).double().mean()):12.2e}{float((p * full * center(v - o)).sum() / (p * full * full).sum()):22.1%}", flush=True)
