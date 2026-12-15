"""Phase 3 hand grading — the same rule as Phase 2: two graders, 1 / 0.5 / 0 per longer answer, working separately
and blind (model names hidden, order shuffled), then settle disagreements together.

    python tools/phase3_grading.py make     # results/phase3/grading/grader_A_blank.xlsx, grader_B_blank.xlsx
    # Faten fills grader_A.xlsx, Shahd fills grader_B.xlsx (column "grade"), each alone; put both in results/phase3/grading/
    python tools/phase3_grading.py apply    # agreement + Cohen's kappa, disagreements.xlsx
    # settle each disagreement together: fill column "final" in disagreements.xlsx, save it, then run apply again
    -> results/phase3/grading/human_grades.csv, used by score.py and tools/scoreboard.py

Identical answers (same question, same text, different models) are graded once and the grade is used for each.
"""
import json
import random
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results/phase3"
G = RES / "grading"
MODELS = ["zero-shot", "few-shot", "lora", "qlora", "unsloth", "gguf"]
norm = lambda s: re.sub(r"\s+", " ", str(s)).strip().lower()


def long_answers():
    tests = pd.read_csv(ROOT / "tests/test_questions.csv", keep_default_na=False).set_index("test_id")
    rows = []
    for m in MODELS:
        f = RES / f"results_{m}.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f, keep_default_na=False)
        for r in df[df.answer_type != "exact"].itertuples():
            rows.append({"model": m, "test_id": r.test_id, "model_answer": r.model_answer})
    return pd.DataFrame(rows), tests


def make():
    G.mkdir(parents=True, exist_ok=True)
    ans, tests = long_answers()
    ans["key"] = ans.test_id + "||" + ans.model_answer.map(norm)
    items = ans.drop_duplicates("key").copy()
    items = items.sample(frac=1, random_state=42).reset_index(drop=True)
    items["item_id"] = [f"p3-{i + 1:03d}" for i in range(len(items))]
    key = ans.merge(items[["key", "item_id"]], on="key")[["item_id", "model", "test_id", "model_answer"]]
    key.to_csv(G / "key_do_not_open_while_grading.csv", index=False)
    t = tests.loc[items.test_id]
    sheet = pd.DataFrame({
        "item_id": items.item_id, "test_id": items.test_id.values, "question": t.customer_input.values,
        "conversation_history": t.conversation_history.values, "expected_answer": t.expected_response.values,
        "rubric_key_points": t.key_points.values, "should_refuse": t.should_refuse.values,
        "model_answer": items.model_answer.values, "grade": "", "comment": ""})
    for g in ["A", "B"]:
        sheet.to_excel(G / f"grader_{g}_blank.xlsx", index=False)
    print(f"{len(ans)} longer answers from {ans.model.nunique()} models -> {len(items)} unique items to grade "
          f"(identical answers graded once). Refusal cases: 1 or 0 only.")


def apply():
    read = lambda f: pd.read_excel(f, sheet_name="grading" if "grading" in pd.ExcelFile(f).sheet_names else 0)
    a = read(G / "grader_A.xlsx").set_index("item_id")
    b = read(G / "grader_B.xlsx").set_index("item_id")
    for name, d in [("A", a), ("B", b)]:
        d["grade"] = pd.to_numeric(d.grade, errors="coerce")     # a grade picked from the list may be saved as text
        bad = d[~d.grade.isin([0, 0.5, 1])]
        if len(bad):
            sys.exit(f"grader {name}: grade must be 0, 0.5 or 1 for every item; check {list(bad.index)[:10]}")
    agree = a.grade == b.grade.reindex(a.index)
    from sklearn.metrics import cohen_kappa_score
    kappa = cohen_kappa_score(a.grade.astype(str), b.grade.reindex(a.index).astype(str))
    info = {"items": int(len(a)), "agreed_first_round": int(agree.sum()), "agreement": float(agree.mean()),
            "cohen_kappa": float(kappa)}
    json.dump(info, open(G / "agreement.json", "w"), indent=2)
    print(f"first-round agreement {info['agreed_first_round']}/{info['items']} = {100 * info['agreement']:.1f}%, "
          f"Cohen's kappa {kappa:.3f}")

    dis_path = G / "disagreements.xlsx"
    dis = a.loc[~agree, ["test_id", "question", "model_answer", "rubric_key_points", "should_refuse"]].copy()
    dis["grade_A"], dis["grade_B"] = a.grade[~agree], b.grade.reindex(a.index)[~agree]
    settled = {}
    if dis_path.exists():
        old = pd.read_excel(dis_path).set_index("item_id")
        if "final" in old:
            settled = old.final.dropna().to_dict()
    dis["final"] = [settled.get(i, "") for i in dis.index]
    dis.reset_index().to_excel(dis_path, index=False)
    missing = [i for i in dis.index if i not in settled]
    if missing:
        print(f"{len(missing)} disagreements to settle together: fill column 'final' in {dis_path.name}, then run apply again")
        return
    final = a.grade.where(agree, pd.Series(settled)).astype(float)
    key = pd.read_csv(G / "key_do_not_open_while_grading.csv", keep_default_na=False)
    key["grade_A"] = key.item_id.map(a.grade)
    key["grade_B"] = key.item_id.map(b.grade)
    key["final_grade"] = key.item_id.map(final)
    key.rename(columns={"model_answer": "graded_answer"})[
        ["item_id", "model", "test_id", "grade_A", "grade_B", "final_grade", "graded_answer"]].to_csv(
        G / "human_grades.csv", index=False)
    print(f"human_grades.csv written: {len(key)} graded answers")


if __name__ == "__main__":
    {"make": make, "apply": apply}[sys.argv[1] if len(sys.argv) > 1 else "make"]()
