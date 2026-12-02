"""Phase 3 — merge the best adapter into the 16-bit base model and make a quantized GGUF file for the laptop.

    python merge_and_convert.py --run lora           # or --run qlora (QLoRA adapters are also merged into fp16)
    python merge_and_convert.py --run lora --push    # also upload the GGUF + Modelfile as <org>/supportpilot-gguf

Steps:
  1. base model in fp16 + adapter -> answers to 5 test questions
  2. merge_and_unload() -> the same 5 answers again; they must match (results/phase3/merge_check.csv)
  3. save the merged model (checkpoints/phase3/merged/) with the base model's original tokenizer files
  4. llama.cpp: convert_hf_to_gguf.py -> F16 GGUF, then llama-quantize -> Q4_K_M
  5. results/phase3/gguf_info.json: sizes, llama.cpp commit; Modelfile for Ollama
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.chat import case_messages
from src.config import hf_login, load_config, set_seed
from src.data_prep import load_tests
from src.lora import folder_mb, generate_chat

LLAMA_CPP = "https://github.com/ggml-org/llama.cpp"
TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json"]

MODELFILE = '''FROM ./{gguf}
# ChatML, the template SmolLM2-Instruct was fine-tuned with. Written over .Messages so earlier turns of a
# conversation (multi-turn test questions) are kept, exactly as apply_chat_template builds them.
# Greedy decoding as in score.py on the GPU: temperature 0 and no repetition penalty (Ollama's default is 1.1).
TEMPLATE """{{{{- range .Messages }}}}<|im_start|>{{{{ .Role }}}}
{{{{ .Content }}}}<|im_end|>
{{{{ end }}}}<|im_start|>assistant
"""
SYSTEM """{system}"""
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|im_start|>"
PARAMETER temperature 0
PARAMETER repeat_penalty 1.0
PARAMETER num_predict {max_new}
'''


def adapter_source(cfg, run):
    local = cfg["work"] / "checkpoints/phase3" / run / "best"
    return str(local) if local.exists() else f"{cfg['phase3']['hub_org']}/{cfg['phase3']['repos'][run]}"


def sh(cmd, **kw):
    print("$", " ".join(map(str, cmd)))
    subprocess.run(list(map(str, cmd)), check=True, **kw)


def write_modelfile(cfg, path, gguf_name):
    p3 = cfg["phase3"]
    Path(path).write_text(MODELFILE.format(gguf=gguf_name, system=p3["system_prompt"], max_new=p3["gen"]["max_new_tokens"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--run", choices=["lora", "qlora", "unsloth"], required=True, help="which adapter to deploy")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--n-check", type=int, default=5)
    ap.add_argument("--skip-gguf", action="store_true", help="merge only (local test without llama.cpp)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    p3, work = cfg["phase3"], cfg["work"]
    set_seed(cfg["seed"])
    src = adapter_source(cfg, args.run)
    print("adapter:", src)

    # 1-2. adapter vs merged on a few test questions
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(p3["model"])
    base = AutoModelForCausalLM.from_pretrained(p3["model"], dtype=torch.float16,
                                                device_map={"": 0} if torch.cuda.is_available() else None)
    model = PeftModel.from_pretrained(base, src)
    model.eval()
    tests = load_tests(cfg).head(args.n_check)
    msgs = [case_messages(c, p3["system_prompt"]) for _, c in tests.iterrows()]
    before = [generate_chat(model, tok, m, p3["gen"])["answer"] for m in msgs]
    merged = model.merge_and_unload()
    after = [generate_chat(merged, tok, m, p3["gen"])["answer"] for m in msgs]
    check = pd.DataFrame({"test_id": tests.test_id, "adapter_answer": before, "merged_answer": after,
                          "same": [a == b for a, b in zip(before, after)]})
    check.to_csv(work / "results/phase3/merge_check.csv", index=False)
    print(check[["test_id", "same"]].to_string(index=False))
    print(f"merged model gives the same answer on {check.same.sum()} of {len(check)} questions")

    # 3. save the merged model with the base model's original tokenizer files (llama.cpp reads these)
    mdir = work / "checkpoints/phase3/merged"
    if mdir.exists():
        shutil.rmtree(mdir)
    merged.save_pretrained(mdir, safe_serialization=True)
    tok.save_pretrained(mdir)
    from huggingface_hub import hf_hub_download
    for f in TOKENIZER_FILES:
        try:
            shutil.copy(hf_hub_download(p3["model"], f), mdir / f)
        except Exception as e:                                      # not every repo has every file
            print(f"  (tokenizer file {f} not copied: {type(e).__name__})")
    del model, merged, base
    torch.cuda.empty_cache()
    if args.skip_gguf:
        return

    # 4. llama.cpp: build the quantizer, convert, quantize
    lc = work / "llama.cpp"
    if not lc.exists():
        sh(["git", "clone", "--depth", "1", LLAMA_CPP, lc])
    commit = subprocess.run(["git", "-C", lc, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    quantize = lc / "build/bin/llama-quantize"
    if not quantize.exists():
        sh(["cmake", "-S", lc, "-B", lc / "build", "-DGGML_CUDA=OFF", "-DLLAMA_CURL=OFF"])
        sh(["cmake", "--build", lc / "build", "--target", "llama-quantize", "-j", os.cpu_count() or 4])
    gdir = work / "checkpoints/phase3/gguf"
    gdir.mkdir(parents=True, exist_ok=True)
    f16 = gdir / "supportpilot-F16.gguf"
    q = p3["gguf"]["quant"]
    q4 = gdir / f"supportpilot-{q}.gguf"
    env = {**os.environ, "PYTHONPATH": str(lc / "gguf-py")}
    sh([sys.executable, lc / "convert_hf_to_gguf.py", mdir, "--outfile", f16, "--outtype", "f16"], env=env)
    sh([quantize, f16, q4, q])

    # 5. record sizes; Modelfile next to the GGUF and in the repository
    info = {"run_deployed": args.run, "adapter": src, "llama_cpp_commit": commit, "quant": q,
            "merged_fp16_gb": folder_mb(mdir) / 1024, "gguf_f16_gb": f16.stat().st_size / 1024 ** 3,
            "gguf_q4_gb": q4.stat().st_size / 1024 ** 3, "gguf_file": q4.name,
            "merge_check_same": int(check.same.sum()), "merge_check_n": len(check)}
    json.dump(info, open(work / "results/phase3/gguf_info.json", "w"), indent=2)
    print(json.dumps(info, indent=2))
    write_modelfile(cfg, gdir / "Modelfile", q4.name)
    write_modelfile(cfg, work / "Modelfile", q4.name)
    f16.unlink()                                                     # 3.4 GB, not needed any more

    if args.push:
        hf_login()
        from huggingface_hub import HfApi
        api = HfApi()
        repo = f"{p3['hub_org']}/{p3['repos']['gguf']}"
        api.create_repo(repo, private=True, exist_ok=True)
        api.upload_file(path_or_fileobj=str(q4), path_in_repo=q4.name, repo_id=repo)
        api.upload_file(path_or_fileobj=str(gdir / "Modelfile"), path_in_repo="Modelfile", repo_id=repo)
        card = GGUF_CARD.format(org=p3["hub_org"], repo=repo, run=args.run, base=p3["model"], q=q, file=q4.name,
                                size=info["gguf_q4_gb"], adapter=p3["repos"][args.run], commit=commit)
        api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=repo)
        print(f"pushed: https://huggingface.co/{repo}")


GGUF_CARD = """---
base_model: {base}
library_name: gguf
pipeline_tag: text-generation
language: en
license: apache-2.0
tags: [customer-support, abcd, gguf, ollama, {q}]
---

# supportpilot-gguf

The SupportPilot model for laptops: [{base}](https://huggingface.co/{base}) with our `{adapter}` adapter merged in
(16-bit), converted with llama.cpp (commit {commit}) and quantized to **{q}** — `{file}`, {size:.2f} GB.
Team SupportPilot (Noor Attoun, Shahd Al-Omari, Faten Jadou, Yaqeen Ziad), Building LLM Systems, Phase 3.

## Run with Ollama

Download `{file}` and `Modelfile` into one folder, then:

```
ollama create supportpilot-model -f Modelfile
ollama run supportpilot-model --verbose
```

The Modelfile uses the ChatML template the model was trained with, our system prompt, stop token `<|im_end|>`
and temperature 0. Scores, speed and the laptop used are in the project's SCOREBOARD.md and report.

Course project; not for real customer support.
"""

if __name__ == "__main__":
    main()
