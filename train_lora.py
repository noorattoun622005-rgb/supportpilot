"""Phase 3 — LoRA (16-bit base model) and QLoRA (4-bit NF4 base model) on the Phase 2 SFT pairs.

    python train_lora.py                 # LoRA: base model in fp16
    python train_lora.py --4bit          # QLoRA: the ONLY change is loading the base model in 4-bit NF4
    python train_lora.py --smoke         # 60-step smoke test (loss falls? memory fits?)
    python train_lora.py --4bit --push   # also upload the best adapter to the team organization on Hugging Face

Same data, adapter, seed and training settings for both runs (config.yaml -> phase3). Writes:
  checkpoints/phase3/<run>/best/                  best adapter (lowest validation loss) + tokenizer
  results/phase3/cost_<run>.json                  memory estimate + trainable params, peak memory, time, adapter size
  results/phase3/figures/<run>_loss.png           training / validation loss
Run each training in its own process (as the Kaggle notebook does), so peak memory belongs to that run only.
"""
import argparse
import math
import time

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments

from src.config import hf_login, load_config, set_seed
from src.lora import (GB, adapter_mb, build_datasets, estimate_memory, push_adapter, save_cost, show_masking,
                      trainable_params)
from src.models import Collator
from src.training import plot_history


def load_base(model_id, four_bit):
    """fp16 base (LoRA) or 4-bit NF4 base with fp16 compute (QLoRA). Nothing else differs."""
    gpu = torch.cuda.is_available()
    kw = dict(dtype=torch.float16 if gpu else torch.float32, device_map={"": 0} if gpu else None)
    if four_bit:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    model.config.use_cache = False
    # identical for both runs: gradient checkpointing, inputs that need gradients for the frozen base
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    return model


def training_args(cfg, out_dir, n_train, max_steps):
    t = cfg["phase3"]["train"]
    steps_per_epoch = math.ceil(n_train / (t["batch_size"] * t["grad_accum"]))
    total = max_steps if max_steps > 0 else steps_per_epoch * t["epochs"]
    return TrainingArguments(
        output_dir=str(out_dir), num_train_epochs=t["epochs"], max_steps=max_steps,
        per_device_train_batch_size=t["batch_size"], per_device_eval_batch_size=t["batch_size"],
        gradient_accumulation_steps=t["grad_accum"], learning_rate=t["lr"], lr_scheduler_type=t["scheduler"],
        warmup_steps=math.ceil(t["warmup_ratio"] * total), weight_decay=0.0, max_grad_norm=1.0,
        eval_strategy="steps", eval_steps=t["eval_steps"], save_strategy="steps", save_steps=t["eval_steps"],
        save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        logging_steps=5, fp16=torch.cuda.is_available(), report_to="none", seed=cfg["seed"], data_seed=cfg["seed"],
        remove_unused_columns=False, dataloader_num_workers=0), total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--4bit", dest="four_bit", action="store_true", help="QLoRA: load the base model in 4-bit NF4")
    ap.add_argument("--smoke", action="store_true", help="60-step smoke test")
    ap.add_argument("--push", action="store_true", help="upload the best adapter to the Hugging Face organization")
    args = ap.parse_args()

    cfg = load_config(args.config)
    p3 = cfg["phase3"]
    run = "qlora" if args.four_bit else "lora"
    name = run + ("_smoke" if args.smoke else "")
    work = cfg["work"]
    out = work / "checkpoints/phase3" / name
    set_seed(cfg["seed"])

    tok = AutoTokenizer.from_pretrained(p3["model"])
    train, val, data_stats = build_datasets(cfg, tok, work / "results/phase3/sft_test_overlap_audit.csv")
    show_masking(train[0], tok)

    # ---- memory estimate, written down BEFORE training
    mcfg = AutoConfig.from_pretrained(p3["model"])
    with torch.device("meta"):                             # count parameters without loading any weights
        n_params = sum(p.numel() for p in AutoModelForCausalLM.from_config(mcfg).parameters())
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()               # the peak below includes loading the base model

    t_load = time.time()
    model = load_base(p3["model"], args.four_bit)
    from peft import LoraConfig, get_peft_model
    lc = p3["lora"]
    model = get_peft_model(model, LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                                             target_modules=lc["target_modules"], bias="none", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    n_train_p, n_all = trainable_params(model)
    estimate = estimate_memory(n_params, n_train_p, 4 if args.four_bit else 16, p3["train"]["batch_size"],
                               data_stats["longest"], mcfg.num_hidden_layers, mcfg.hidden_size)
    print(f"memory estimate before training ({run}): {estimate['estimate_gb']:.2f} GB "
          f"(weights {estimate['weights_gb']:.2f}, LoRA+Adam {estimate['lora_and_adam_gb']:.2f}, "
          f"activations {estimate['activations_gb']:.2f}, overhead {estimate['overhead_gb']:.2f})")
    load_gb = torch.cuda.memory_allocated() / GB if torch.cuda.is_available() else 0.0

    targs, total_steps = training_args(cfg, out / "trainer", len(train), p3["train"]["smoke_steps"] if args.smoke else -1)
    set_seed(cfg["seed"])
    trainer = Trainer(model=model, args=targs, train_dataset=train, eval_dataset=val, data_collator=Collator(tok.pad_token_id))
    t0 = time.time()
    trainer.train()
    minutes = (time.time() - t0) / 60
    peak_gb = torch.cuda.max_memory_allocated() / GB if torch.cuda.is_available() else 0.0

    best = out / "best"
    trainer.model.save_pretrained(best)                    # best checkpoint (load_best_model_at_end=True)
    tok.save_pretrained(best)
    st = trainer.state
    cost = {"run": run, "method": "QLoRA (4-bit NF4 base)" if args.four_bit else "LoRA (16-bit base)",
            "model": p3["model"], "smoke_test": args.smoke, "steps": st.global_step, "planned_steps": total_steps,
            "epochs": st.epoch, "trainable_params": n_train_p, "all_params": n_all, "base_params": n_params,
            "memory_estimate_gb": estimate["estimate_gb"], "memory_estimate": estimate,
            "memory_after_load_gb": load_gb, "peak_gpu_gb": peak_gb, "train_minutes": minutes,
            "adapter_mb": adapter_mb(best), "best_val_loss": st.best_metric,
            "best_step": getattr(st, "best_global_step", None), "best_checkpoint": st.best_model_checkpoint,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch": torch.__version__, **data_stats, "log_history": st.log_history}
    save_cost(work / f"results/phase3/cost_{name}.json", cost)
    plot_history(st.log_history, cost["best_step"],
                 f"{cost['method']} — {p3['model'].split('/')[-1]}, lr {p3['train']['lr']}",
                 work / f"results/phase3/figures/{name}_loss.png")
    print(f"\n{cost['method']}: peak GPU {peak_gb:.2f} GB (estimate {estimate['estimate_gb']:.2f} GB), "
          f"{minutes:.1f} min, adapter {cost['adapter_mb']:.1f} MB, best val loss {st.best_metric:.4f} "
          f"at step {cost['best_step']}")

    if args.push and not args.smoke:
        hf_login()
        push_adapter(cfg, run, trainer.model, tok, cost)


if __name__ == "__main__":
    main()
