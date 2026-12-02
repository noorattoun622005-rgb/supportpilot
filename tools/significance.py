"""Paired bootstrap over the 30 test questions: is a difference in accuracy larger than test-set noise?

Usage:  python tools/significance.py
Reads the Phase 3 results with the final human grades, and the Phase 2 SFT results.
Writes results/phase3/significance_bootstrap.csv.
"""
import numpy as np
import pandas as pd

N_BOOT, SEED = 10_000, 42
P3 = "results/phase3"


def scores(model):
    if model == "phase2-sft":
        d = pd.read_csv("results/phase2/results_sft.csv")
    else:
        d = pd.read_csv(f"{P3}/results_{model}.csv")
        h = pd.read_csv(f"{P3}/grading/human_grades.csv")
        h = h[h.model == model].set_index("test_id").final_grade
        d = d.set_index("test_id")
        d.loc[h.index, "score"] = h
        d = d.reset_index()
    return d.set_index("test_id").score.astype(float).sort_index()


def main():
    rng = np.random.default_rng(SEED)
    best = scores("lora")
    others = {"Phase 2 SFT (135M)": "phase2-sft", "3-shot prompt": "few-shot", "zero-shot": "zero-shot",
              "QLoRA": "qlora", "laptop GGUF": "gguf"}
    idx = rng.integers(0, len(best), size=(N_BOOT, len(best)))
    rows = []
    for name, m in others.items():
        o = scores(m).reindex(best.index)
        diff = (best - o).to_numpy()
        boot = diff[idx].mean(axis=1) * 100
        rows.append({"comparison": f"LoRA vs {name}", "difference_pts": round(diff.mean() * 100, 1),
                     "ci95_low": round(np.percentile(boot, 2.5), 1), "ci95_high": round(np.percentile(boot, 97.5), 1),
                     "questions_lora_better": int((diff > 0).sum()), "questions_other_better": int((diff < 0).sum())})
    out = pd.DataFrame(rows)
    out.to_csv(f"{P3}/significance_bootstrap.csv", index=False)
    print(out.to_string(index=False))
    se = np.sqrt(best.mean() * (1 - best.mean()) / len(best)) * 100
    print(f"\nStandard error of one accuracy at n={len(best)}: about {se:.1f} points")


if __name__ == "__main__":
    main()
