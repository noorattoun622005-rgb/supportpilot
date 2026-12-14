import os, json, math, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
import unsloth                                        # before transformers
from unsloth import FastLanguageModel
import torch, yaml
from transformers import Trainer, TrainingArguments
from src.chat import pair_messages, encode_chat
from src.data_prep import split_pairs
from src.models import Collator

CFG = yaml.safe_load(open("config.yaml")); P3, SEED = CFG["phase3"], CFG["seed"]
L, T = P3["lora"], P3["train"]
qlora = json.load(open("results/phase3/cost_qlora.json"))
STEPS = qlora["steps"]                                # exactly the same number of steps as the QLoRA run
torch.manual_seed(SEED)

torch.cuda.reset_peak_memory_stats()
model, tok = FastLanguageModel.from_pretrained(P3["model"], max_seq_length=T["max_length"], load_in_4bit=True,
                                               dtype=torch.float16)
model = FastLanguageModel.get_peft_model(model, r=L["r"], lora_alpha=L["alpha"], lora_dropout=L["dropout"], bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth", random_state=SEED)
model.print_trainable_parameters()
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

pairs = [json.loads(l) for l in open("data/sft_pairs.jsonl")] + [json.loads(l) for l in open("data/sft_policy.jsonl")]
tr, va = split_pairs(pairs, {"seed": SEED, "sft": {"val_frac": T["val_frac"]}})
enc = lambda ps: [encode_chat(pair_messages(p, P3["system_prompt"]), tok, T["max_length"]) for p in ps]
train_data, val_data = enc(tr), enc(va)

args = TrainingArguments(output_dir="checkpoints/phase3/unsloth/trainer", max_steps=STEPS,
    per_device_train_batch_size=T["batch_size"], per_device_eval_batch_size=T["batch_size"],
    gradient_accumulation_steps=T["grad_accum"], learning_rate=T["lr"], lr_scheduler_type=T["scheduler"],
    warmup_steps=math.ceil(T["warmup_ratio"] * STEPS), eval_strategy="steps", eval_steps=T["eval_steps"],
    save_strategy="steps", save_steps=T["eval_steps"], save_total_limit=2, load_best_model_at_end=True,
    metric_for_best_model="eval_loss", greater_is_better=False, logging_steps=5, fp16=True, report_to="none",
    seed=SEED, data_seed=SEED, remove_unused_columns=False)
trainer = Trainer(model=model, args=args, train_dataset=train_data, eval_dataset=val_data,
                  data_collator=Collator(tok.pad_token_id))
t0 = time.time(); trainer.train(); minutes = (time.time() - t0) / 60
peak = torch.cuda.max_memory_allocated() / 1024 ** 3
trainer.model.save_pretrained("checkpoints/phase3/unsloth/best"); tok.save_pretrained("checkpoints/phase3/unsloth/best")
size = sum(f.stat().st_size for f in __import__("pathlib").Path("checkpoints/phase3/unsloth/best").glob("adapter_*")) / 1024 ** 2
st = trainer.state
cost = {"run": "unsloth", "method": "QLoRA with Unsloth (4-bit base)", "model": P3["model"], "steps": st.global_step,
        "planned_steps": STEPS, "epochs": st.epoch, "trainable_params": trainable, "all_params": qlora["all_params"],
        "base_params": qlora["base_params"], "memory_estimate_gb": qlora["memory_estimate_gb"],
        "peak_gpu_gb": peak, "train_minutes": minutes, "adapter_mb": size, "best_val_loss": st.best_metric,
        "best_step": getattr(st, "best_global_step", None), "unsloth": unsloth.__version__,
        "transformers": __import__("transformers").__version__, "log_history": st.log_history}
json.dump(cost, open("results/phase3/cost_unsloth.json", "w"), indent=2, default=str)
print(f"Unsloth: peak {peak:.2f} GB vs QLoRA {qlora['peak_gpu_gb']:.2f} GB | {minutes:.1f} min vs "
      f"{qlora['train_minutes']:.1f} min | best val loss {st.best_metric:.4f} vs {qlora['best_val_loss']:.4f}")

from src.config import load_config
from src.lora import push_adapter
cfg = load_config()
cfg["phase3"]["repos"] = {k: v + os.environ.get("SP_REPO_SUFFIX", "") for k, v in cfg["phase3"]["repos"].items()}
push_adapter(cfg, "unsloth", trainer.model, tok, cost)
