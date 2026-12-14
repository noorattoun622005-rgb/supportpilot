"""Phase 3 shared code: data, memory estimate, cost measurements, generation and Hub upload for the
LoRA / QLoRA / Unsloth runs. Used by train_lora.py, train_unsloth.py, merge_and_convert.py and score.py."""
import json
import math
import time
from pathlib import Path

import torch

from .chat import encode_chat, pair_messages
from .data_prep import check_overlap, load_pairs, load_tests, split_pairs

GB = 1024 ** 3


# ---------------------------------------------------------------- data
def build_datasets(cfg, tok, audit_csv):
    """The 591 Phase 2 SFT pairs plus the return / refund policy pairs (data/sft_policy.jsonl, made by
    tools/make_policy_sft.py) in the messages format, split 90 / 10 by paraphrase group.
    Set phase3.extra_sft_pairs to null in config.yaml to train on the 591 Phase 2 pairs only (the first run)."""
    p3 = cfg["phase3"]
    pairs, tests = load_pairs(cfg), load_tests(cfg)
    extra = p3.get("extra_sft_pairs")
    if extra:
        added = [json.loads(l) for l in open(cfg["work"] / extra)]
        print(f"+ {len(added)} policy pairs from {extra}")
        pairs = pairs + added
    check_overlap(pairs, tests, audit_csv)                        # never train on test questions
    split_cfg = {"seed": cfg["seed"], "sft": {"val_frac": p3["train"]["val_frac"]}}
    train_pairs, val_pairs = split_pairs(pairs, split_cfg)
    enc = lambda ps: [encode_chat(pair_messages(p, p3["system_prompt"]), tok, p3["train"]["max_length"]) for p in ps]
    train, val = enc(train_pairs), enc(val_pairs)
    n_loss = sum(sum(l != -100 for l in e["labels"]) for e in train)
    n_all = sum(len(e["labels"]) for e in train)
    stats = {"train_pairs": len(train), "val_pairs": len(val), "train_tokens": n_all, "loss_tokens": n_loss,
             "longest": max(len(e["input_ids"]) for e in train + val)}
    print(f"SFT data: {len(train)} train / {len(val)} validation pairs; loss on {n_loss:,} of {n_all:,} tokens "
          f"({100 * n_loss / n_all:.0f}%, answers only); longest example {stats['longest']} tokens")
    return train, val, stats


def show_masking(example, tok, n=40):
    """Print the end of one training example token by token: the prompt is -100, the answer is in the loss."""
    parts = [f"[{tok.decode([t])!r}:{'LOSS' if l != -100 else '-100'}]" for t, l in zip(example["input_ids"], example["labels"])]
    print("example (last tokens):", " ".join(parts[-n:]))


# ---------------------------------------------------------------- memory estimate (Chapter 2, slides 44-45)
def estimate_memory(n_params, n_trainable, bits, batch, seq_len, n_layers, hidden):
    """Rough GPU memory (GB) before training:
    weights (2 bytes/param in fp16, ~0.55 bytes/param in NF4 incl. scales and the fp16 embeddings)
    + LoRA params in fp32 with Adam: 4 (weight) + 4 (grad) + 8 (two Adam moments) = 16 bytes per trainable param
    + activations with gradient checkpointing: about batch x seq x hidden x layers x 2 bytes x ~10
    + ~0.5 GB CUDA / PyTorch overhead."""
    weights = n_params * (2 if bits == 16 else 0.55)
    adapter = n_trainable * 16
    activations = batch * seq_len * hidden * n_layers * 2 * 10
    overhead = 0.5 * GB
    total = weights + adapter + activations + overhead
    return {"weights_gb": weights / GB, "lora_and_adam_gb": adapter / GB, "activations_gb": activations / GB,
            "overhead_gb": overhead / GB, "estimate_gb": total / GB, "assumed_seq_len": seq_len}


# ---------------------------------------------------------------- measurements
def folder_mb(path):
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 1024 ** 2


def adapter_mb(path):
    """Size on disk of the saved adapter (weights + config, without tokenizer files)."""
    files = [f for f in Path(path).glob("adapter_*") if f.is_file()]
    return sum(f.stat().st_size for f in files) / 1024 ** 2


def trainable_params(model):
    t = sum(p.numel() for p in model.parameters() if p.requires_grad)
    a = sum(p.numel() for p in model.parameters())
    return t, a


def save_cost(out_json, row):
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    json.dump(row, open(out_json, "w"), indent=2, default=str)
    print(json.dumps({k: v for k, v in row.items() if k != "log_history"}, indent=2, default=str))


# ---------------------------------------------------------------- generation (same settings for every model)
@torch.no_grad()
def generate_chat(model, tok, messages, gen):
    """Greedy decoding with the model's chat template; stops at <|im_end|> (the EOS token)."""
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
    t0 = time.perf_counter()
    out = model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False, num_beams=1,
                         max_new_tokens=gen["max_new_tokens"], eos_token_id=tok.eos_token_id,
                         pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    if model.device.type == "cuda":
        torch.cuda.synchronize()
    new = out[0, ids.shape[1]:]
    stopped = len(new) > 0 and int(new[-1]) == tok.eos_token_id
    return {"answer": tok.decode(new, skip_special_tokens=True).strip(), "latency_s": time.perf_counter() - t0,
            "new_tokens": int(len(new)), "stopped": bool(stopped)}


# ---------------------------------------------------------------- Hugging Face Hub
CARD = """---
base_model: {base}
library_name: peft
pipeline_tag: text-generation
language: en
license: apache-2.0
tags: [customer-support, abcd, lora, {tag}]
---

# {name}

{method} adapter for [{base}](https://huggingface.co/{base}), fine-tuned to answer AcmeCorp customer-support
questions (ABCD v1.1). Team SupportPilot (Noor Attoun, Shahd Al-Omari, Faten Jadou, Yaqeen Ziad), Building LLM
Systems, Phase 3.

- **Base model:** {base} ({base_load})
- **Training data:** the 591 Phase 2 SFT question-answer pairs written from the ABCD guidelines, in the messages
  format with the model's own ChatML template (533 train / 58 validation; no overlap with the 30 test questions).
- **Settings:** LoRA r=16, alpha=32, dropout 0.05, all linear layers; learning rate 2e-4 (cosine, 10% warm-up),
  effective batch 16 (2 x 8), up to 3 epochs, loss on assistant answers only, validation every 25 steps,
  best checkpoint by validation loss, seed 42, fp16 on one T4.
- **Cost:** {cost}

## Scores on our 30 test questions

{scores}

## Use

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("{repo}")
base = AutoModelForCausalLM.from_pretrained("{base}", dtype="float16")
model = PeftModel.from_pretrained(base, "{repo}")
messages = [{{"role": "system", "content": "{system}"}},
            {{"role": "user", "content": "How do I check my refund status?"}}]
ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
print(tok.decode(model.generate(ids, max_new_tokens=128, do_sample=False)[0, ids.shape[1]:], skip_special_tokens=True))
```

Course project; not for real customer support.
"""


def model_card(cfg, run, cost, scores="See SCOREBOARD.md in the project repository."):
    p3 = cfg["phase3"]
    repo = f"{p3['hub_org']}/{p3['repos'][run]}"
    method = {"lora": "LoRA (16-bit base model)", "qlora": "QLoRA (4-bit NF4 base model)",
              "unsloth": "QLoRA with Unsloth (4-bit base model)"}[run]
    base_load = "fp16" if run == "lora" else "loaded in 4-bit NF4 for training"
    cost_txt = (f"{cost['trainable_params']:,} trainable parameters; peak GPU memory {cost['peak_gpu_gb']:.2f} GB; "
                f"training time {cost['train_minutes']:.1f} min; adapter {cost['adapter_mb']:.1f} MB; "
                f"best validation loss {cost['best_val_loss']:.4f}")
    return repo, CARD.format(base=p3["model"], name=p3["repos"][run], method=method, base_load=base_load, tag=run,
                             cost=cost_txt, scores=scores, repo=repo, system=p3["system_prompt"])


def push_adapter(cfg, run, model, tok, cost):
    from huggingface_hub import HfApi
    repo, card = model_card(cfg, run, cost)
    model.push_to_hub(repo, private=True)
    tok.push_to_hub(repo, private=True)
    HfApi().upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=repo, commit_message="Model card")
    print(f"pushed: https://huggingface.co/{repo}")
    return repo
