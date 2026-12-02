"""Scores any model on the 30 test questions with one method, and saves one results file per model.

Phase 2 (small model, custom template):
    python score.py                                  # base, cpt, sft (+ held-out perplexity)
    python score.py --ask SP-07 SP-25                # the same questions answered by the three models, side by side
Phase 3 (SmolLM2-1.7B-Instruct, its own chat template, system prompt from config.yaml):
    python score.py --phase 3 --models zero-shot few-shot lora qlora
    python score.py --phase 3 --models unsloth
    python score.py --phase 3 --models gguf --api ollama      # the laptop model through Ollama's OpenAI API
    python score.py --phase 3 --models gguf --api lmstudio    # ... or LM Studio's
    python score.py --phase 3 --models zero-shot lora gguf --api ollama --ask SP-07 SP-25

Every model: greedy decoding (temperature 0), at most 128 new tokens, the same scoring rule:
exact match for the 12 short answers; for the 18 longer answers the final grade of our two graders, used only when
the answer is word for word the one that was graded (otherwise the provisional keyword rubric, flagged "grade it").
Results: results/phase2/results_<model>.csv, results/phase3/results_<model>.csv and summary_<model>.json.
SCOREBOARD.md is built by tools/scoreboard.py (Phase 2 rows copied exactly as reported, Phase 3 rows added).
"""
import argparse
import json
import platform
import time

import pandas as pd

from src.config import ROOT, hf_login, load_config
from src.data_prep import load_pairs, load_tests
from src.scoring import is_refusal, load_human_grades, predicted_action, same_text, score_case, summarize

P2_NAMES = {"base": "Small model, base", "cpt": "+ continued pretraining", "sft": "+ SFT"}
P3_NAMES = {"zero-shot": "Larger model, zero-shot", "few-shot": "Larger model, 3-shot prompt",
            "lora": "Larger model + SFT, LoRA (16-bit base)", "qlora": "Larger model + SFT, QLoRA (4-bit base)",
            "unsloth": "Larger model + SFT, QLoRA with Unsloth", "gguf": "Best model, Q4_K_M GGUF on a laptop"}


def score_rows(name, tests, generate, grades):
    """Run one model over the test set; generate(case) -> {answer, latency_s, new_tokens, stopped}."""
    rows = []
    for _, c in tests.iterrows():
        g = generate(c)
        s, note = score_case(c, g["answer"])
        source = "exact" if c.answer_type == "exact" else "provisional"
        if c.answer_type != "exact" and (name, c.test_id) in grades:
            graded_answer, grade = grades[(name, c.test_id)]
            if same_text(g["answer"], graded_answer):
                s, source, note = grade, "human", "final grade of the two graders"
            else:
                note += " | NEW ANSWER: grade it by hand"
        rows.append({"test_id": c.test_id, "question": c.customer_input, "conversation_history": c.conversation_history,
                     "expected_action": c.expected_action, "expected_answer": c.expected_response,
                     "answer_type": c.answer_type, "model_answer": g["answer"],
                     "predicted_action": predicted_action(g["answer"]), "refused": is_refusal(g["answer"]),
                     "score": s, "score_source": source, "note": note, "latency_s": round(g["latency_s"], 3),
                     "new_tokens": g["new_tokens"], "stopped": g["stopped"],
                     **({"tokens_per_s": g["tokens_per_s"]} if "tokens_per_s" in g else {})})
        print(f"[{name}] {c.test_id} score={s:<4} ({source}) | {g['answer'][:90]!r}")
    return pd.DataFrame(rows)


def side_by_side(results, tests, names):
    for t in tests.test_id:
        print(f"\n{t}: {tests.set_index('test_id').loc[t, 'customer_input']}")
        for name, df in results.items():
            r = df.set_index("test_id").loc[t]
            print(f"  {names[name]:<42} score {r.score:<4} | {r.model_answer[:220]}")


# ---------------------------------------------------------------- Phase 2
def run_phase2(args, cfg, tests):
    from src.data_prep import heldout_texts
    from src.models import generate_answer, load_model, load_tokenizer, pack, perplexity, resolve
    from src.template import parse_history
    grades = load_human_grades(ROOT / cfg["paths"]["human_grades"])
    tok = load_tokenizer(cfg["base_model"])
    held = None
    if not (args.no_ppl or args.ask):
        held = pack(heldout_texts(cfg), tok, cfg["cpt"]["block_size"], keep_remainder=True)
    results, ppl = {}, {}
    for name in args.models or ["base", "cpt", "sft"]:
        print(f"\n=== {P2_NAMES[name]}  ({resolve(cfg, name)})")
        model = load_model(resolve(cfg, name))
        gen = lambda c: generate_answer(model, tok, parse_history(c.conversation_history), c.customer_input, cfg["gen"])
        results[name] = score_rows(name, tests, gen, grades)
        if held is not None:
            ppl[name] = perplexity(model, held, tok.pad_token_id)
            print(f"held-out perplexity: {ppl[name]:.3f}")
        del model
    if args.ask:
        return side_by_side(results, tests, P2_NAMES)
    out = cfg["work"] / "results/phase2"
    for name, df in results.items():
        df.to_csv(out / f"results_{name}.csv", index=False)
        json.dump({**summarize(df), **({"perplexity": ppl[name]} if name in ppl else {})},
                  open(out / f"summary_{name}.json", "w"), indent=2)
        print(f"{P2_NAMES[name]}: accuracy {100 * summarize(df)['accuracy']:.1f}%")


# ---------------------------------------------------------------- Phase 3
def hf_generator(cfg, name):
    """zero-shot / few-shot: the base instruct model; lora / qlora / unsloth: fp16 base + adapter (the same fp16
    base the adapter is merged into for deployment)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.chat import case_messages, few_shot_turns
    from src.lora import generate_chat
    p3 = cfg["phase3"]
    tok = AutoTokenizer.from_pretrained(p3["model"])
    model = AutoModelForCausalLM.from_pretrained(p3["model"], dtype=torch.float16,
                                                 device_map={"": 0} if torch.cuda.is_available() else None)
    if name in ("lora", "qlora", "unsloth"):
        from peft import PeftModel
        local = cfg["work"] / "checkpoints/phase3" / name / "best"
        src = str(local) if local.exists() else f"{p3['hub_org']}/{p3['repos'][name]}"
        print("adapter:", src)
        model = PeftModel.from_pretrained(model, src)
    model.eval()
    shots = few_shot_turns(load_pairs(cfg), p3["few_shot_ids"]) if name == "few-shot" else ()
    return lambda c: generate_chat(model, tok, case_messages(c, p3["system_prompt"], shots), p3["gen"]), model


def api_generator(cfg, api):
    """The laptop model through the OpenAI-compatible API of Ollama or LM Studio (temperature 0)."""
    import requests
    from src.chat import case_messages
    p3 = cfg["phase3"]
    url = p3["local_api"][api].rstrip("/") + "/chat/completions"

    def gen(c):
        body = {"model": p3["local_api"]["model_name"], "messages": case_messages(c, p3["system_prompt"]),
                "temperature": 0, "max_tokens": p3["gen"]["max_new_tokens"], "stream": False}
        t0 = time.perf_counter()
        r = requests.post(url, json=body, timeout=600)
        r.raise_for_status()
        dt = time.perf_counter() - t0
        j = r.json()
        n = j.get("usage", {}).get("completion_tokens", 0)
        return {"answer": j["choices"][0]["message"]["content"].strip(), "latency_s": dt, "new_tokens": n,
                "stopped": j["choices"][0].get("finish_reason") == "stop", "tokens_per_s": n / dt if dt else 0}
    return gen


def laptop_info(api):
    info = {"os": f"{platform.system()} {platform.release()}", "processor": platform.processor(),
            "machine": platform.machine(), "python": platform.python_version(), "api": api}
    if platform.system() == "Windows":
        try:
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            info["processor"] = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except Exception:
            pass
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 1024 ** 3, 1)
        info["cpu_cores"] = psutil.cpu_count(logical=False)
    except ImportError:
        info["ram_gb"] = "install psutil to record"
    return info


def run_phase3(args, cfg, tests):
    grades = load_human_grades(ROOT / "results/phase3/grading/human_grades.csv")
    out = cfg["work"] / "results/phase3"
    results = {}
    for name in args.models:
        print(f"\n=== {P3_NAMES[name]}")
        if name == "gguf":
            if not args.api:
                raise SystemExit("gguf runs on the laptop: add --api ollama (or --api lmstudio)")
            gen, model = api_generator(cfg, args.api), None
        else:
            hf_login()
            gen, model = hf_generator(cfg, name)
        results[name] = score_rows(name, tests, gen, grades)
        if model is not None:
            import torch
            del model
            torch.cuda.empty_cache()
    if args.ask:
        return side_by_side(results, tests, P3_NAMES)
    for name, df in results.items():
        df.to_csv(out / f"results_{name}.csv", index=False)
        s = summarize(df)
        if name == "gguf":
            s.update(tokens_per_s=float(df.tokens_per_s.mean()), laptop=laptop_info(args.api))
        json.dump(s, open(out / f"summary_{name}.json", "w"), indent=2, default=str)
        print(f"{P3_NAMES[name]}: accuracy {100 * s['accuracy']:.1f}% (provisional until graded), refusal accuracy "
              f"{100 * s['refusal_accuracy']:.1f}%, {s['to_grade']} answers still to grade by hand")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--phase", type=int, choices=[2, 3], default=2)
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--api", choices=["ollama", "lmstudio"], help="Phase 3: score the local model through this app")
    ap.add_argument("--ask", nargs="+", metavar="TEST_ID", help="only show the answers to these test questions")
    ap.add_argument("--no-ppl", action="store_true", help="Phase 2: skip perplexity")
    ap.add_argument("--quick", action="store_true", help="first 5 questions only")
    args = ap.parse_args()

    cfg = load_config(args.config, quick=args.quick)
    tests = load_tests(cfg)
    if args.ask:
        tests = tests[tests.test_id.isin(args.ask)]
    elif args.quick:
        tests = tests.head(5)
    if args.phase == 2:
        from src.config import set_seed
        set_seed(cfg["seed"])
        hf_login()
        run_phase2(args, cfg, tests)
    else:
        if not args.models:
            raise SystemExit("--models is required for Phase 3, e.g. --models zero-shot few-shot lora qlora")
        run_phase3(args, cfg, tests)


if __name__ == "__main__":
    main()
