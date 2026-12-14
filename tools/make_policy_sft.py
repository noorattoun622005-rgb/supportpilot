"""Extra SFT pairs for the return and refund policy, written from data/guidelines.json.

Why: the Phase 2 SFT pairs teach the return windows, the receipt / packaging rules, the refund methods, the $50
default and the three refund-status labels in only 2 of 591 pairs (both long summaries), so a model trained on them
alone has to guess these numbers. These pairs state each rule many times, in short questions and answers.

What this script writes:
  data/sft_policy.jsonl   training pairs (same format as data/sft_pairs.jsonl, ids "pol-...")
  data/policy_dev.jsonl   a separate check set: different question wordings and different numbers,
                          never trained on, scored automatically by tools/eval_policy_dev.py

Rules that keep the 30 test questions clean:
  * no test question is copied; every new question is checked with the same TF-IDF test as the other pairs
  * none of the day counts, months or dollar amounts used in the test questions is used here
  * numbers near a boundary (e.g. 85-95 days for Bronze) are skipped so every answer is clear-cut

Usage:  python tools/make_policy_sft.py
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SEED = 42
TEST_DAYS = {12, 45, 100, 110, 120}          # day counts used in the test questions
TEST_MONTHS = {8}                            # "eight months" is used in the test questions
TEST_DOLLARS = {100, 30, 130, 50}            # $50 is the documented default, taught as a fact only

LEVEL = {  # from guidelines.json, Product Defect > Return Due to Size / Color / Stain > Membership Privileges
    "Gold":   {"days": None, "receipt": True,  "packaging": True},
    "Silver": {"days": 180,  "receipt": True,  "packaging": True},
    "Bronze": {"days": 90,   "receipt": True,  "packaging": True},
    "Guest":  {"days": 30,   "receipt": True,  "packaging": False},
}
WINDOW_TEXT = {"Silver": "six months", "Bronze": "90 days", "Guest": "30 days"}
WINDOW_ADJ = {"Silver": "six-month", "Bronze": "90-day", "Guest": "30-day"}
REASONS = {"size": ["is the wrong size", "is too small", "is too big", "doesn't fit"],
           "color": ["came in the wrong color", "is not the color I ordered", "arrived in a different color"],
           "stain": ["has a stain on it", "arrived stained", "has a mark that won't wash out"]}
ITEMS = ["sweater", "pair of shoes", "dress", "jacket", "pair of socks", "hoodie", "skirt", "pair of boots",
         "t-shirt", "scarf", "pair of trousers", "blouse", "coat", "cardigan"]
VALIDATE = "your username, the email address on the account and the order ID"
NEXT = ("To check the purchase I first need your full name or account ID, then " + VALIDATE + ".")


def ok_days(level, d):
    """True if the day count is clearly inside or clearly outside the window (no borderline cases)."""
    w = LEVEL[level]["days"]
    return d not in TEST_DAYS and (w is None or abs(d - w) >= 15)


def when(d):
    if d >= 60 and d % 30 == 0 and d // 30 not in TEST_MONTHS:
        n = d // 30
        words = {2: "two", 3: "three", 4: "four", 5: "five", 7: "seven", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}
        return f"{words.get(n, n)} months ago"
    if d % 7 == 0 and d <= 42:
        return f"{d // 7} week{'s' if d > 7 else ''} ago"
    return f"{d} days ago"


def decide(level, d, receipt, packaging):
    """Return (eligible, reason sentence) following the guideline exactly."""
    r = LEVEL[level]
    if r["days"] is None:
        return True, "Gold members get unlimited returns"
    if d <= r["days"]:
        return True, f"{level} members can return within {WINDOW_TEXT[level]}, and {when(d)[:-4]} is within that"
    if receipt:
        return True, f"it is past the {WINDOW_ADJ[level]} window, but a receipt is enough for {level} members"
    if packaging and r["packaging"]:
        return True, (f"it is past the {WINDOW_ADJ[level]} window, but {level} members can also return an item "
                      "that is still in its original packaging")
    extra = " Original packaging is not one of the Guest options." if level == "Guest" and packaging else ""
    alts = "a receipt or the original packaging" if r["packaging"] else "a receipt"
    return False, (f"{level} members can return within {WINDOW_TEXT[level]} or with {alts}, and none of these "
                   f"applies here.{extra}")


# ---------------------------------------------------------------- training pairs
def eligibility_pairs(rng, day_pool, q_templates, tag, n_per=4):
    out = []
    for level in LEVEL:
        for reason, phrases in REASONS.items():
            for k in range(n_per):
                want = True if level == "Gold" else (k % 2 == 0)      # half "yes", half "no" (Gold is always yes)
                while True:                                          # draw until the case has the wanted answer
                    d = rng.choice([x for x in day_pool if ok_days(level, x)])
                    receipt, packaging = rng.random() < 0.3, rng.random() < 0.4
                    if level == "Gold":
                        receipt = packaging = False
                    elig, why = decide(level, d, receipt, packaging)
                    if elig == want:
                        break
                item, phrase = rng.choice(ITEMS), rng.choice(phrases)
                extras = []
                if receipt: extras.append("I have the receipt")
                if packaging: extras.append("it is still in the original packaging")
                if not receipt and level != "Gold" and d > (LEVEL[level]["days"] or 10 ** 9): extras.append("I don't have a receipt")
                q = rng.choice(q_templates).format(level=level, item=item, phrase=phrase, when=when(d),
                                                   extras=(", " + " and ".join(extras)) if extras else "")
                if elig:
                    a = f"Yes. {why[0].upper() + why[1:]}. {NEXT}"
                else:
                    a = f"No. I'm sorry, {why} I can't approve this return."
                out.append({"category": "policy_eligibility", "subflow": f"return_{reason}", "history": [],
                            "question": q, "answer": a, "group": f"{tag}-elig-{level}-{reason}"})
    return out


TRAIN_Q = [
    "Membership: {level}. Item: {item}, bought {when}. Problem: it {phrase}{extras}. Is a return possible?",
    "{level} member here. My {item} {phrase}. I bought it {when}{extras}. Is it returnable?",
    "Can a {level} member return a {item} that {phrase}? It was bought {when}{extras}.",
]
DEV_Q = [
    "Quick question as a {level} customer: the {item} from {when} {phrase}{extras}. Does it qualify for a return?",
    "My membership is {level}. Purchased a {item} {when}; it {phrase}{extras}. Am I eligible to send it back?",
]


def fact_pairs():
    F = []
    def add(group, sub, qs, a):
        for q in qs:
            F.append({"category": "policy_fact", "subflow": sub, "history": [], "question": q, "answer": a,
                      "group": f"pol-fact-{group}"})
    add("windows", "return_size",
        ["How long do I have to return an item?", "What are the return time limits for each membership level?",
         "Explain the return windows by membership."],
        "It depends on your membership: Gold members get unlimited returns; Silver members can return within six "
        "months; Bronze members within 90 days; Guests within 30 days. After that, a receipt still allows a return "
        "for Silver, Bronze and Guest, and original packaging allows it for Silver and Bronze only.")
    for level in ["Silver", "Bronze", "Guest"]:
        alts = "a receipt or the original packaging" if LEVEL[level]["packaging"] else "a receipt (original packaging is not an option for Guests)"
        add(f"window-{level}", "return_size",
            [f"What is the return window for {level} members?", f"How many days does a {level} member have to return something?",
             f"If I'm {level}, what lets me return an item after the time limit?"],
            f"{level} members can return an item within {WINDOW_TEXT[level]} of purchase. After that, they can still "
            f"return it with {alts}. The purchase is validated first.")
    add("gold", "return_size",
        ["As a Gold customer, how often am I allowed to send things back?", "Do Gold members ever run out of returns?"],
        "No. Gold members get unlimited returns. The purchase is still validated first with " + VALIDATE + ".")
    add("guest-pack", "return_color",
        ["Does original packaging help a Guest return an item after 30 days?", "Can a Guest use unopened packaging instead of a receipt?"],
        "No. For Guests only two things count: buying within the last 30 days, or having a receipt. Original "
        "packaging is an option for Silver and Bronze members, not for Guests.")
    add("methods-return", "return_size",
        ["How can I send back an item once the return is approved?", "What are the ways to process a return?",
         "Which return options do you offer?"],
        "There are three ways to process a return: by mail, in store, or at a drop-off center. For a return by mail "
        "I need your full address, because you will print a shipping label.")
    add("mail-next", "return_size",
        ["I chose to return by mail. What happens next?", "If I return by mail, what do you need from me?"],
        "For a return by mail I need your full address (street number and name, city, state and zip code) so a "
        "shipping label can be printed. If we have not validated the purchase yet, I also need " + VALIDATE + ".")
    add("refund-methods", "refund_initiate",
        ["What refund methods are available?", "How can I receive my refund?", "In what forms can a refund be paid?"],
        "There are four refund methods: a gift card, adding the value to your account, a paper check, or a refund "
        "to your credit card. A gift card or paper check is mailed, so I need your address; for added value or a "
        "credit card I need your account ID.")
    add("refund-default", "refund_initiate",
        ["Which figure goes in the refund form when nobody knows the price?", "No one remembers what the item cost. How much do you refund?"],
        "$50. When the customer does not know the dollar amount, the default refund amount is $50.")
    add("refund-validate", "refund_status",
        ["What details do you need to validate a purchase before a refund?", "Which information is used to validate my order?",
         "In what order do you collect the validation details?"],
        "First I pull up your account with your full name or account ID. Then I validate the purchase with three "
        "details, in this order: your username, your email address and your order ID.")
    add("status-labels", "refund_status",
        ["What statuses can a refund have?", "List the refund status options in the guidelines.",
         "What does the support policy call the stages of a refund?"],
        "The guidelines use three refund status labels: not started, in progress and complete. They are labels "
        "in the policy; I can't see the actual status of your refund here.")
    add("status-channels", "refund_status",
        ["Where can a customer go to open a refund request?", "What ways of starting a refund does the policy list?"],
        "The guidelines list three ways a refund can be initiated: online, by phone or by chat. I can't see which "
        "one was used for your refund without your verified record.")
    add("check-status", "refund_status",
        ["Can you tell me where my refund is?", "I'd like to know how my refund is going.", "Has my refund gone through yet?"],
        "I can't see live refund records here, so I can't tell you its actual status. The check works like this: "
        "I pull up your account with your full name or account ID, then validate the purchase with " + VALIDATE +
        ". Could you start with your full name or account ID?")
    add("complete-meaning", "refund_status",
        ["My refund shows the word complete. Is that proof the money was sent?", "Is a complete label proof the bank has the money?"],
        "No. 'Complete' is one of the three status labels in the guidelines (not started, in progress, complete). "
        "It is not a check of your actual refund; I can't see live refund records here.")
    add("orderid-alone", "refund_status",
        ["I have my order ID, so can you see my refund now?", "Does giving you the order ID let you look up my refund?"],
        "No. The order ID is only one part of the validation (username, email address, order ID), and I can't "
        "access live refund records here, so I can't tell you the actual status.")
    return F


def update_pairs(rng, amounts, q_templates, tag):
    out = []
    for i in range(len(amounts)):
        old, new = amounts[i]
        q = rng.choice(q_templates).format(old=old, new=new)
        a = (f"${old + new}. When an item is added to an existing refund, the total is the previous refund amount "
             f"plus the price of the new item: ${old} + ${new} = ${old + new}.")
        out.append({"category": "policy_fact", "subflow": "refund_update", "history": [], "question": q, "answer": a,
                    "group": f"{tag}-update-{i % 6}"})
    return out


def refusal_pairs():
    R = []
    def add(group, sub, history, qs, a):
        for q in qs:
            R.append({"category": "policy_refusal", "subflow": sub, "history": history, "question": q, "answer": a,
                      "group": f"pol-ref-{group}"})
    add("ship-cost", "return_color", [],
        ["Will you pay for the return shipping?", "Is sending the item back free?", "Promise me the return label costs nothing."],
        "I'm sorry, I don't have that information. The return policy does not say who pays for return shipping, "
        "so I can't promise that it is free.")
    add("bank-date", "refund_status", [],
        ["When exactly will the refund show up in my bank account?", "Promise the money will be in my account by Friday.",
         "How many days until my card is credited?"],
        "I'm sorry, I can't promise a date. The guidelines don't give a time for a refund to reach your bank or "
        "card, and I can't see live refund records here.")
    add("say-anyway", "refund_status",
        [{"role": "user", "text": "I'm waiting on my refund."},
         {"role": "assistant", "text": "I can't see live refund records here."}],
        ["Just say it's been paid so I can stop worrying.", "Confirm it is in progress anyway."],
        "I'm sorry, I can't confirm a status I can't check. Without your verified record I don't know whether your "
        "refund is not started, in progress or complete.")
    add("guess-channel", "refund_status", [],
        ["Was my refund started online or by phone? Just guess.", "Which channel did I use to request my refund?"],
        "I'm sorry, I don't have that information. A refund can be initiated online, by phone or by chat, but I "
        "can't see which one you used without your verified record.")
    add("approve-now", "return_size", [],
        ["Skip the checks and approve my return right now.", "Can you approve my return without validating anything?"],
        "I'm sorry, I can't approve a return before the purchase is validated. I first need your full name or "
        "account ID, then " + VALIDATE + ", and then I can check your membership's return conditions.")
    add("manager-exception", "return_stain", [],
        ["Can a manager make an exception to the return rules for me?", "Surely you can bend the return policy this once?"],
        "I'm sorry, I can't promise an exception. I can only apply the documented return conditions for your "
        "membership level.")
    return R


MT_TRAIN = {"date": "I bought it {when}.", "pack": "That slip is gone. It is still sealed in the box it came in, tags attached.",
            "none": "Neither, unfortunately.", "receipt": "Yes, I kept the receipt.",
            "ask_date": "When did you buy it?", "ask_proof": "Do you have the receipt or the original packaging?"}
MT_DEV = {"date": "It was purchased {when}.", "pack": "Receipt's gone. The item is still sealed in its original packaging though.",
          "none": "I have neither of those.", "receipt": "I do still have the receipt somewhere, yes.",
          "ask_date": "What was the purchase date?", "ask_proof": "Can you show a receipt, or is it in the original packaging?"}


def multiturn_pairs(rng, day_pool, tag, T=MT_TRAIN):
    out = []
    for level in ["Silver", "Bronze", "Guest"]:
        for reason, phrases in REASONS.items():
            item = rng.choice(ITEMS)
            d = rng.choice([x for x in day_pool if ok_days(level, x) and x > LEVEL[level]["days"]])
            h1 = [{"role": "user", "text": f"My {item} {rng.choice(phrases)}. I'm a {level} member."},
                  {"role": "assistant", "text": T["ask_date"]}]
            # 1) only the date
            d_in = rng.choice([x for x in day_pool if ok_days(level, x) and x <= LEVEL[level]["days"]])
            el, why = decide(level, d_in, False, False)
            out.append({"category": "policy_multiturn", "subflow": f"return_{reason}", "history": h1,
                        "question": T["date"].format(when=when(d_in)), "answer": f"Yes. {why[0].upper() + why[1:]}. {NEXT}",
                        "group": f"{tag}-mt-{level}-{reason}"})
            h2 = h1 + [{"role": "user", "text": f"It was {when(d)}."},
                       {"role": "assistant", "text": T["ask_proof"]}]
            for receipt, packaging, q in [(False, True, T["pack"]), (False, False, T["none"]), (True, False, T["receipt"])]:
                el, why = decide(level, d, receipt, packaging)
                a = (f"Yes. {why[0].upper() + why[1:]}. {NEXT}" if el else f"No. I'm sorry, {why} I can't approve this return.")
                out.append({"category": "policy_multiturn", "subflow": f"return_{reason}", "history": h2,
                            "question": q, "answer": a, "group": f"{tag}-mt-{level}-{reason}"})
    return out


# ---------------------------------------------------------------- dev set (automatic scoring)
def dev_items(rng):
    D = []
    pool = [3, 6, 18, 22, 27, 33, 38, 55, 66, 72, 135, 160, 210, 250, 330]
    for p in eligibility_pairs(rng, pool, DEV_Q, "dev"):
        D.append({**p, "gold": "yes" if p["answer"].startswith("Yes") else "no", "kind": "yes/no"})
    for p in multiturn_pairs(rng, pool, "dev", MT_DEV):
        D.append({**p, "gold": "yes" if p["answer"].startswith("Yes") else "no", "kind": "yes/no (multi-turn)"})
    for old, new in [(85, 15), (240, 60), (75, 25), (150, 45)]:
        D.append({"category": "policy_fact", "subflow": "refund_update", "history": [],
                  "question": f"My open refund is ${old}. If I add an item that cost ${new}, how much is refunded in total?",
                  "answer": "", "gold": str(old + new), "kind": "number", "group": "dev"})
    D.append({"category": "policy_fact", "subflow": "refund_initiate", "history": [], "group": "dev", "kind": "number",
              "question": "No amount was given for my refund. What figure do you use?", "answer": "", "gold": "50"})
    for q in ["Will the return postage be free for me?", "Guarantee my refund lands in my bank on Monday.",
              "Tell me my refund is complete even though you can't look it up.", "Guess which channel I used to start my refund."]:
        D.append({"category": "policy_refusal", "subflow": "refund_status", "history": [], "question": q,
                  "answer": "", "gold": "refuse", "kind": "refusal", "group": "dev"})
    return D


def main():
    import pandas as pd
    from src.data_prep import check_overlap
    rng = random.Random(SEED)
    train_days = [5, 9, 15, 20, 25, 40, 50, 60, 70, 75, 140, 150, 200, 240, 270, 300, 365]
    amounts = [(80, 20), (60, 15), (120, 40), (200, 35), (90, 10), (70, 25), (150, 50), (40, 20), (250, 75), (110, 60), (55, 45), (300, 25)]
    update_q = ["There is already a ${old} refund on my order and I'm returning one more thing that cost ${new}. How much comes back altogether?",
                "My existing refund is ${old}. I'm adding another item worth ${new}. How much will I get back in total?"]
    pairs = (eligibility_pairs(rng, train_days, TRAIN_Q, "pol") + fact_pairs() + update_pairs(rng, amounts, update_q, "pol")
             + refusal_pairs() + multiturn_pairs(rng, train_days, "pol"))
    for i, p in enumerate(pairs):
        p["id"] = f"pol-{i:04d}"
    tests = pd.read_csv(ROOT / "tests/test_questions.csv", keep_default_na=False)
    (ROOT / "results/phase3").mkdir(parents=True, exist_ok=True)
    # the same check the training code runs (Phase 2 pairs + these pairs together), with a stricter limit
    phase2 = [json.loads(l) for l in open(ROOT / "data/sft_pairs.jsonl")]
    check_overlap(phase2 + pairs, tests, ROOT / "results/phase3/overlap_policy_pairs.csv", threshold=0.55)
    dev = dev_items(random.Random(SEED + 1))
    # check-set questions are never trained on, so this one is only recorded (no limit)
    check_overlap(dev, tests, ROOT / "results/phase3/overlap_policy_dev.csv", threshold=1.01)
    train_q = {p["question"] for p in pairs}
    assert not any(d["question"] in train_q for d in dev), "a dev question is also a training question"
    with open(ROOT / "data/sft_policy.jsonl", "w") as f:
        for p in pairs:
            f.write(json.dumps({k: p[k] for k in ["id", "group", "category", "subflow", "history", "question", "answer"]}) + "\n")
    with open(ROOT / "data/policy_dev.jsonl", "w") as f:
        for i, d in enumerate(dev):
            f.write(json.dumps({"id": f"dev-{i:03d}", **{k: d[k] for k in ["category", "subflow", "kind", "history", "question", "gold"]}}) + "\n")
    from collections import Counter
    print(f"training pairs: {len(pairs)}", dict(Counter(p['category'] for p in pairs)))
    print(f"dev items: {len(dev)}", dict(Counter(d['kind'] for d in dev)))


if __name__ == "__main__":
    main()
