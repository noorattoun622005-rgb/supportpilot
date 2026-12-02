"""Phase 3: the model's OWN chat template (ChatML for SmolLM2-Instruct), not the Phase 2 custom template.

Every SFT pair and every test question becomes a list of messages:
    [system] + earlier turns + [user question] (+ [assistant answer] for training)
`tokenizer.apply_chat_template` turns it into text. Training labels are -100 on everything before the assistant
answer, so the loss is on the answer (and its end token) only.
"""
from .template import parse_history


def to_messages(system, history, question, answer=None):
    msgs = [{"role": "system", "content": system}] if system else []
    for t in history:
        msgs.append({"role": t["role"], "content": t.get("content", t.get("text", ""))})
    msgs.append({"role": "user", "content": question})
    if answer is not None:
        msgs.append({"role": "assistant", "content": answer})
    return msgs


def pair_messages(pair, system):
    """An SFT pair from data/sft_pairs.jsonl -> messages (with the answer)."""
    return to_messages(system, pair["history"], pair["question"], pair["answer"])


def few_shot_turns(pairs, ids):
    """3 SFT pairs written as earlier user/assistant turns (the 3-shot prompt). Never test questions."""
    by_id = {p["id"]: p for p in pairs}
    turns = []
    for i in ids:
        p = by_id[i]
        turns += [{"role": "user", "content": p["question"]}, {"role": "assistant", "content": p["answer"]}]
    return turns


def case_messages(case, system, shots=()):
    """A test question (row of tests/test_questions.csv) -> messages for generation."""
    history = list(shots) + parse_history(case["conversation_history"])
    return to_messages(system, history, case["customer_input"])


def encode_chat(messages, tok, max_length):
    """Token ids and labels: -100 on the prompt (system, history, question), labels on the assistant answer."""
    prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(messages, tokenize=False)
    if not full.startswith(prompt):
        raise ValueError("chat template: the prompt is not a prefix of the full conversation")
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"]
    if f_ids[:len(p_ids)] != p_ids:
        raise ValueError("tokenization of the prompt changed inside the full conversation")
    f_ids = f_ids[:max_length]
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    return {"input_ids": f_ids, "labels": labels[:len(f_ids)]}
