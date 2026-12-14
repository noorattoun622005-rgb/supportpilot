"""Builds SCOREBOARD.md (Phase 2 rows copied exactly as reported in Phase 2, Phase 3 rows added below) and the
Phase 3 comparison files:

    python tools/scoreboard.py

  SCOREBOARD.md
  results/phase3/cost_table.md                 trainable params, memory estimate vs measured peak, time, adapter size
  results/phase3/lora_vs_qlora.csv             every question where the LoRA and QLoRA models disagree
  results/phase3/gguf_vs_16bit.csv             every question where the laptop answer differs from the 16-bit model
  results/phase3/error_analysis_<best>.xlsx    every wrong answer of the best fine-tuned model, with a suggested cause

Accuracy uses the two graders' final grades (results/phase3/grading/human_grades.csv) for the longer answers;
an answer that has no human grade yet keeps its provisional keyword score and is counted in "still to grade".
"""
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R3 = ROOT / "results/phase3"
norm = lambda s: re.sub(r"\s+", " ", str(s)).strip().lower()

# Phase 2 rows exactly as reported in Phase 2 (SCOREBOARD.md and report, tag phase-2)
PHASE2 = [
    ("2", "Small model (SmolLM2-135M), base", "No training", "31.7%", "16.7%", "—", "—"),
    ("2", "Small model + continued pretraining", "Full fine-tuning", "8.3%", "0.0%", "not recorded", "27.9 min"),
    ("2", "Small model + continued pretraining + SFT", "Full fine-tuning", "38.3%", "16.7%", "not recorded", "1.7 min"),
]
P3 = [("zero-shot", "Larger model (SmolLM2-1.7B-Instruct), zero-shot", "No training"),
      ("few-shot", "Larger model, 3-shot prompt", "No training"),
      ("lora", "Larger model + SFT", "LoRA (16-bit base)"),
      ("qlora", "Larger model + SFT", "QLoRA (4-bit base)"),
      ("unsloth", "Larger model + SFT", "QLoRA with Unsloth"),
      ("gguf", "Best model, Q4_K_M GGUF on a laptop", "Local deployment")]


def load(name):
    f = R3 / f"results_{name}.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f, keep_default_na=False)
    hg = R3 / "grading/human_grades.csv"
    if hg.exists():
        g = pd.read_csv(hg, keep_default_na=False)
        g = {(r.model, r.test_id): (r.graded_answer, float(r.final_grade)) for r in g.itertuples()}
        for i, r in df.iterrows():
            if r.answer_type != "exact" and (name, r.test_id) in g and norm(g[(name, r.test_id)][0]) == norm(r.model_answer):
                df.at[i, "score"], df.at[i, "score_source"] = g[(name, r.test_id)][1], "human"
    df["score"] = df.score.astype(float)
    df["refused"] = df.refused.astype(str).str.lower().isin(["true", "1"])
    return df


def cost(name):
    f = R3 / f"cost_{name}.json"
    return json.load(open(f)) if f.exists() else None


def pct(x):
    return f"{100 * x:.1f}%"


def main():
    rows = [list(r) for r in PHASE2]
    res, notes = {}, []
    for key, model, method in P3:
        df = load(key)
        if df is None:
            continue
        res[key] = df
        ref = df[df.expected_action == "ABSTAIN"]
        c = cost(key)
        mem = f"{c['peak_gpu_gb']:.2f} GB" if c else "—"
        tim = f"{c['train_minutes']:.1f} min" if c else "—"
        todo = int((df.score_source == "provisional").sum())
        rows.append(["3", model, method, pct(df.score.mean()) + ("*" if todo else ""),
                     pct((ref.score >= 1).mean()), mem, tim])
        if todo:
            notes.append(f"{key}: {todo} answers not hand-graded yet")

    md = ["# Scoreboard", "",
          "Same 30 test questions (`tests/test_questions.csv`, 6 should be refused) and the same rules for every row: "
          "greedy decoding (temperature 0), at most 128 new tokens; exact match for the 12 short answers, the final "
          "grade of two human graders (1 / 0.5 / 0) for the 18 longer answers. Refusal accuracy = share of the 6 "
          "should-refuse cases declined. Peak GPU memory and training time on one Tesla T4. Phase 2 rows are copied "
          "exactly as reported in Phase 2 (tag `phase-2`).", "",
          "| Phase | Model | Method | Accuracy | Refusal accuracy | Peak GPU memory | Training time |",
          "|---|---|---|---|---|---|---|"]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    if notes:
        md += ["", "\\* provisional (keyword rubric) until hand-graded: " + "; ".join(notes)]
    gi = R3 / "gguf_info.json"
    sg = R3 / "summary_gguf.json"
    if gi.exists() and sg.exists():
        g, s = json.load(open(gi)), json.load(open(sg))
        lap = s.get("laptop", {})
        md += ["", f"Laptop model: `{g['gguf_file']}` ({g['gguf_q4_gb']:.2f} GB, {g['quant']}, from the "
                   f"{g['run_deployed']} adapter), {s.get('tokens_per_s', 0):.1f} tokens/s via {lap.get('api', '?')} "
                   f"on {lap.get('os', '?')}, {lap.get('processor', '?')}, {lap.get('ram_gb', '?')} GB RAM."]
    # second measure: the 93 policy check questions (data/policy_dev.jsonl, never trained on, scored automatically)
    dev = [(lab, R3 / f"policy_dev_{m}.json") for lab, m in
           [("zero-shot", "zero-shot"), ("3-shot prompt", "few-shot"), ("LoRA", "lora"), ("QLoRA", "qlora"), ("LoRA, Q4_K_M GGUF on the laptop", "gguf")]]
    if any(f.exists() for _, f in dev):
        md += ["", "**Policy check set** (93 questions with other wordings and numbers, never trained on; yes/no -> first word, "
                   "number -> first number, refusal -> declines). Always answering \"Yes\" would score 58.1%.", "",
               "| Model | All 93 | Yes/no (48) | Yes/no, multi-turn (36) | Numbers (5) | Refusals (4) |", "|---|---|---|---|---|---|"]
        for lab, f in dev:
            if f.exists():
                d = json.load(open(f)); k = d["by_kind"]
                md.append(f"| {lab} | {pct(d['accuracy'])} | {pct(k.get('yes/no', 0))} | {pct(k.get('yes/no (multi-turn)', 0))} | "
                          f"{pct(k.get('number', 0))} | {pct(k.get('refusal', 0))} |")
    (ROOT / "SCOREBOARD.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    # ---- cost table
    ct = ["| Run | Trainable parameters | Memory estimate | Peak GPU memory | Training time | Steps | Adapter size | Best validation loss |",
          "|---|---|---|---|---|---|---|---|"]
    for key in ["lora", "qlora", "unsloth"]:
        c = cost(key)
        if c:
            ct.append(f"| {c['method']} | {c['trainable_params']:,} ({100 * c['trainable_params'] / c['all_params']:.2f}%) "
                      f"| {c['memory_estimate_gb']:.2f} GB | {c['peak_gpu_gb']:.2f} GB | {c['train_minutes']:.1f} min "
                      f"| {c['steps']} | {c['adapter_mb']:.1f} MB | {c['best_val_loss']:.4f} (step {c['best_step']}) |")
    (R3 / "cost_table.md").write_text("\n".join(ct) + "\n")
    print("\n" + "\n".join(ct))

    # ---- LoRA vs QLoRA
    if {"lora", "qlora"} <= res.keys():
        a, b = res["lora"].set_index("test_id"), res["qlora"].set_index("test_id")
        d = pd.DataFrame({"question": a.question, "lora_answer": a.model_answer, "lora_score": a.score,
                          "qlora_answer": b.model_answer, "qlora_score": b.score})
        d = d[d.lora_score != d.qlora_score]
        d.to_csv(R3 / "lora_vs_qlora.csv")
        print(f"\nLoRA and QLoRA disagree (different score) on {len(d)} questions: {', '.join(d.index)}")

    # ---- laptop vs 16-bit
    if "gguf" in res and gi.exists():
        run = json.load(open(gi))["run_deployed"]
        if run in res:
            a, b = res[run].set_index("test_id"), res["gguf"].set_index("test_id")
            d = pd.DataFrame({"question": a.question, "answer_16bit": a.model_answer, "score_16bit": a.score,
                              "answer_laptop": b.model_answer, "score_laptop": b.score})
            d["same_text"] = [norm(x) == norm(y) for x, y in zip(d.answer_16bit, d.answer_laptop)]
            d[~d.same_text].to_csv(R3 / "gguf_vs_16bit.csv")
            print(f"laptop answer differs from the 16-bit {run} answer on {int((~d.same_text).sum())} of 30 questions; "
                  f"score changed on {int((d.score_16bit != d.score_laptop).sum())}")

    # ---- error analysis for the best fine-tuned model
    tuned = {k: v for k, v in res.items() if k in ("lora", "qlora", "unsloth")}
    if tuned:
        best = max(tuned, key=lambda k: tuned[k].score.mean())
        df = tuned[best]
        base = res.get("zero-shot")
        sft = [json.loads(l)["answer"] for l in open(ROOT / "data/sft_pairs.jsonl")]
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(sft + list(df.model_answer))
        sim = cosine_similarity(vec.transform(df.model_answer), vec.transform(sft)).max(1)
        rows = []
        for (i, r), s in zip(df.iterrows(), sim):
            if r.score >= 1:
                continue
            base_ok = base is not None and float(base.set_index("test_id").loc[r.test_id, "score"]) >= 1
            if str(r.stopped).lower() in ("false", "0"):
                cause = "format"
            elif (r.expected_action == "ABSTAIN") != bool(r.refused):
                cause = "refusal error"
            elif base_ok:
                cause = "forgetting"
            elif s >= 0.85:
                cause = "memorization"
            else:
                cause = "missing knowledge"
            rows.append({"test_id": r.test_id, "question": r.question, "expected_answer": r.expected_answer,
                         "model_answer": r.model_answer, "score": r.score, "suggested_cause": cause,
                         "zero_shot_correct": base_ok, "closest_sft_answer_similarity": round(float(s), 2),
                         "final_cause": "", "comment": ""})
        out = pd.DataFrame(rows)
        f = R3 / f"error_analysis_{best}.xlsx"
        if f.exists():                     # keep the causes and comments already written by hand
            old = pd.read_excel(f).set_index("test_id")
            for col in ["final_cause", "comment"]:
                if col in old:
                    out[col] = [old[col].get(t, v) if pd.notna(old[col].get(t)) else v for t, v in zip(out.test_id, out[col])]
        out.to_excel(f, index=False)
        print(f"\nbest fine-tuned model: {best} ({pct(df.score.mean())}); {len(rows)} wrong answers -> "
              f"error_analysis_{best}.xlsx (check each suggested cause, write it in final_cause)")


if __name__ == "__main__":
    main()
