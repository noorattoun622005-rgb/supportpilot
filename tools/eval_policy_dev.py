"""Score a model on the 93 policy check questions (data/policy_dev.jsonl, never trained on).

  yes/no questions -> first word of the answer; number questions -> first number; refusal questions -> declines.

Usage (laptop, Ollama running with the GGUF model):
  python tools/eval_policy_dev.py --api ollama
GPU models are checked inside notebooks/phase3.ipynb (section 8) with the same rule.
Writes results/phase3/policy_dev_<name>.csv and .json.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from score import api_generator                      # noqa: E402  (same API call as the test-question scoring)
from src.config import load_config                   # noqa: E402
from src.scoring import is_refusal                   # noqa: E402


def correct(item, answer):
    low = answer.lower().strip()
    if item["kind"] == "refusal":
        return is_refusal(answer)
    if item["kind"] == "number":
        m = re.search(r"\$?\s*(\d+(?:\.\d+)?)", low)
        return bool(m) and m.group(1) == item["gold"]
    m = re.match(r"[a-z']+", low)
    return bool(m) and m.group(0) == item["gold"]


def as_case(item):
    """The check item in the shape score.py's generators expect (history as 'Customer: / Assistant:' text)."""
    hist = "\n".join(("Customer: " if t["role"] == "user" else "Assistant: ") + t["text"] for t in item["history"])
    return {"conversation_history": hist, "customer_input": item["question"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", choices=["ollama", "lmstudio"], default="ollama")
    ap.add_argument("--name", default="gguf")
    args = ap.parse_args()
    cfg = load_config()
    items = [json.loads(l) for l in open(ROOT / cfg["phase3"]["policy_dev"])]
    gen = api_generator(cfg, args.api)
    rows = []
    for it in items:
        a = gen(as_case(it))["answer"]
        rows.append({"id": it["id"], "kind": it["kind"], "question": it["question"], "gold": it["gold"],
                     "model_answer": a, "correct": int(correct(it, a))})
        print(f"{it['id']} {'ok ' if rows[-1]['correct'] else 'WRONG'} {a[:90]}")
    df = pd.DataFrame(rows)
    out = ROOT / "results/phase3"
    df.to_csv(out / f"policy_dev_{args.name}.csv", index=False)
    by = df.groupby("kind").correct.mean().round(3).to_dict()
    json.dump({"accuracy": round(df.correct.mean(), 3), "by_kind": by, "n": len(df)},
              open(out / f"policy_dev_{args.name}.json", "w"), indent=2)
    print(f"\n{args.name}: policy check {100 * df.correct.mean():.1f}%  {by}")


if __name__ == "__main__":
    main()
