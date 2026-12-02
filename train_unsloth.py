"""Phase 3 — the QLoRA run repeated with Unsloth (same model, data, rank, learning rate, batch size and number of
steps as train_lora.py --4bit), to test Unsloth's speed and memory claims on our own data.

    python train_unsloth.py                  # needs `pip install unsloth` (see notebooks/run_unsloth_kaggle.ipynb)
    python train_unsloth.py --push           # also upload the adapter as <org>/supportpilot-unsloth

The number of steps is taken from results/phase3/cost_qlora.json, so both runs do exactly the same work.
Writes checkpoints/phase3/unsloth/best/, results/phase3/cost_unsloth.json, results/phase3/figures/unsloth_loss.png.
"""
import argparse
import json
import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")   # before unsloth/torch touch CUDA
import unsloth  # noqa: F401  (must be imported before transformers)
from unsloth import FastLanguageModel

import torch
from transformers import AutoConfig, Trainer

from src.config import hf_login, load_config, set_seed
from src.lora import GB, adapter_mb, build_datasets, estimate_memory, push_adapter, save_cost, trainable_params
from src.models import Collator
from src.training import plot_history
from train_lora import training_args


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--steps", type=int, default=None, help="default: the step count of the QLoRA run")
    args = ap.parse_args()

    cfg = load_config(args.config)
    p3, work = cfg["phase3"], cfg["work"]
    qlora = json.load(open(work / "results/phase3/cost_qlora.json"))
    steps = args.steps or qlora["steps"]
    print(f"same number of steps as the QLoRA run: {steps}")
    set_seed(cfg["seed"])

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model, tok = FastLanguageModel.from_pretrained(p3["model"], max_seq_length=p3["train"]["max_length"],
                                                   load_in_4bit=True, dtype=torch.float16)
    lc = p3["lora"]
    model = FastLanguageModel.get_peft_model(
        model, r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"], bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=cfg["seed"])
    model.print_trainable_parameters()
    n_train_p, n_all = trainable_params(model)
    load_gb = torch.cuda.memory_allocated() / GB

    train, val, data_stats = build_datasets(cfg, tok, work / "results/phase3/sft_test_overlap_audit.csv")
    mcfg = AutoConfig.from_pretrained(p3["model"])
    estimate = estimate_memory(qlora["base_params"], n_train_p, 4, p3["train"]["batch_size"], data_stats["longest"],
                               mcfg.num_hidden_layers, mcfg.hidden_size)

    out = work / "checkpoints/phase3/unsloth"
    targs, _ = training_args(cfg, out / "trainer", len(train), steps)
    set_seed(cfg["seed"])
    trainer = Trainer(model=model, args=targs, train_dataset=train, eval_dataset=val, data_collator=Collator(tok.pad_token_id))
    t0 = time.time()
    trainer.train()
    minutes = (time.time() - t0) / 60
    peak_gb = torch.cuda.max_memory_allocated() / GB

    best = out / "best"
    trainer.model.save_pretrained(best)
    tok.save_pretrained(best)
    import unsloth as us
    st = trainer.state
    cost = {"run": "unsloth", "method": "QLoRA with Unsloth (4-bit base)", "model": p3["model"], "smoke_test": False,
            "steps": st.global_step, "planned_steps": steps, "epochs": st.epoch, "trainable_params": n_train_p,
            "all_params": n_all, "base_params": qlora["base_params"], "memory_estimate_gb": estimate["estimate_gb"],
            "memory_estimate": estimate, "memory_after_load_gb": load_gb, "peak_gpu_gb": peak_gb,
            "train_minutes": minutes, "adapter_mb": adapter_mb(best), "best_val_loss": st.best_metric,
            "best_step": getattr(st, "best_global_step", None), "best_checkpoint": st.best_model_checkpoint,
            "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "unsloth": getattr(us, "__version__", "?"), **data_stats, "log_history": st.log_history}
    save_cost(work / "results/phase3/cost_unsloth.json", cost)
    plot_history(st.log_history, cost["best_step"], f"QLoRA with Unsloth — {p3['model'].split('/')[-1]}",
                 work / "results/phase3/figures/unsloth_loss.png")
    print(f"\nUnsloth: peak {peak_gb:.2f} GB vs QLoRA {qlora['peak_gpu_gb']:.2f} GB; "
          f"{minutes:.1f} min vs {qlora['train_minutes']:.1f} min; best val loss {st.best_metric:.4f} "
          f"vs {qlora['best_val_loss']:.4f}")

    if args.push:
        hf_login()
        push_adapter(cfg, "unsloth", trainer.model, tok, cost)


if __name__ == "__main__":
    main()
