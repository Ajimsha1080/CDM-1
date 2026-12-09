#!/usr/bin/env python3
"""Builds AI-made messages for the loan_hardship and access_request example packs, with the answers known by construction.

Every message is invented, from hand-written phrases. Test messages use phrases that never appear in training
messages, so a test score shows whether the meaning was learned rather than the wording. Results on this data describe
these invented messages, not real borrowers or employees.

    python scripts/make_ai_workflow_messages.py      # writes research/datasets/ai_made_<pack>_{train,test}.jsonl
"""

import argparse
import json
import os
import random
import re
import sys

# --- loan_hardship ---------------------------------------------------------------------------------------------

LOAN = {
    "wants_more_time": {
        "yes": (["Can I have more time to pay?", "Could you pause my payments for a few months?",
                 "I would like to set up a payment plan.", "Please give me an extra month.",
                 "Is it possible to delay this month's payment?", "Can we spread the balance over smaller payments?",
                 "I need a break from repayments for now.", "Please extend my due date."],
                ["Would you let me pay a little later?", "Could the instalments be put on hold?",
                 "I'd like to split what I owe into monthly chunks.", "Can the deadline be pushed back?"]),
        "no": (["I don't need any extra time.", "I will pay the full amount on the due date.",
                "No payment plan is needed.", "I'm not asking to delay anything."],
               ["I can settle it on schedule.", "There's no need to postpone my payments."]),
        "unknown": (["What is my current balance?", "When is my next payment due?", "Can you send me my statement?",
                     "How do I update my address?"],
                    ["Which account is this for?", "Where can I see my payment history?"]),
    },
    "hardship_stated": {
        "yes": (["I lost my job last month.", "I have been in hospital for weeks.", "My hours at work were cut.",
                 "Our house was flooded.", "My partner passed away recently.", "I was made redundant.",
                 "I'm off work with a long illness.", "The factory where I worked closed down."],
                ["I was laid off in the spring.", "A serious operation has kept me from earning.",
                 "A fire destroyed our flat.", "My employer stopped paying wages."]),
        "no": (["Nothing has changed with my job.", "My income is the same as before.",
                "I'm not having any money problems.", "Everything is fine at work."],
               ["My finances are stable.", "I am still fully employed."]),
        "unknown": (["I have a question about my loan.", "This is about account 4471.", "I'm writing about my payments."],
                    ["Regarding my repayment schedule.", "A quick question on my agreement."]),
    },
    "disputes_debt": {
        "yes": (["I don't owe this money.", "The amount on the letter is wrong.", "I never took out this loan.",
                 "This balance is far too high.", "You have charged me twice.", "That debt is not mine."],
                ["The figure you quote is incorrect.", "I already paid this off.", "Someone else opened this account."]),
        "no": (["I know I owe the balance.", "The amount is correct.", "I accept the debt is mine."],
               ["I agree with the figure you sent.", "I'm not disputing what I owe."]),
        "unknown": (["", ""], ["", ""]),
    },
}

# --- access_request --------------------------------------------------------------------------------------------

SYSTEMS = (["the CRM", "Salesforce", "the finance ledger", "Jira", "the HR portal", "the data warehouse", "GitHub",
            "the billing system"],
           ["the payroll tool", "Confluence", "the analytics dashboard", "the customer database"])

ACCESS = {
    "names_system": {
        "yes": (["I need access to {s}.", "Please give me a login for {s}.", "Can I get an account on {s}?",
                 "Requesting access to {s}."],
                ["Could you open {s} for me?", "I'd like to be added to {s}."]),
        "no": (["I'm not sure which system I need.", "I don't know the name of the tool."],
               ["Whichever system it is, I need in.", "I can't remember what the tool is called."]),
        "unknown": (["I need some access, please.", "Can you set up my permissions?", "Please sort out my access."],
                    ["I'm missing some permissions.", "Could you help with my account rights?"]),
    },
    "states_business_reason": {
        "yes": (["I'm taking over the quarterly report.", "My manager asked me to review the invoices.",
                 "I joined the sales team this week.", "I need it to fix a customer's order.",
                 "It's for the audit starting Monday."],
                ["I'm covering for a colleague on leave.", "The new project I lead depends on it.",
                 "I have to reconcile last month's accounts."]),
        "no": (["I just want to look around.", "No particular reason.", "I'm curious about what's in there."],
               ["I'd simply like to browse it.", "There isn't really a work need."]),
        "unknown": (["", ""], ["", ""]),
    },
    "asks_admin_rights": {
        "yes": (["I need admin rights.", "Please make me an administrator.", "I need root access.",
                 "Give me full permissions."],
                ["I'd like owner-level control.", "Grant me superuser privileges."]),
        "no": (["Read-only access is enough.", "I don't need admin rights.", "Normal user access is fine."],
               ["Viewing rights will do.", "No elevated permissions are needed."]),
        "unknown": (["", ""], ["", ""]),
    },
}

OPEN = (["", "", "Hi, ", "Hello, ", "Dear team, ", "Good morning. "], ["", "Hey, ", "To whom it may concern, "])
CLOSE = (["", "", " Thanks.", " Regards, J.", " Thank you!"], ["", " Cheers.", " Many thanks."])
PACKS = {"loan_hardship": LOAN, "access_request": ACCESS}


def build(rng, pools, test):
    k = 1 if test else 0
    system = rng.choice(SYSTEMS[k])
    parts, labels = [], {}
    for question, answers in pools.items():
        answer = rng.choices(["yes", "no", "unknown"], [45, 25, 30])[0]
        labels[question] = answer
        phrase = rng.choice(answers[answer][k]).format(s=system)
        if phrase:
            parts.append(phrase)
    if not parts:
        return None
    if rng.random() < 0.5:
        rng.shuffle(parts)
    text = rng.choice(OPEN[k]) + " ".join(parts) + rng.choice(CLOSE[k])
    style = rng.random()
    if style < 0.1:
        text = text.lower()
    elif style < 0.18:
        text = re.sub(r"[.!?,]", "", text)
    return {"text": text.strip(), **labels, "synthetic": True}


def generate(pools, n, seed, test):
    rng, out, seen = random.Random(seed), [], set()
    tries = 0
    while len(out) < n and tries < n * 200:
        tries += 1
        row = build(rng, pools, test)
        if row is None or row["text"].lower() in seen:
            continue
        seen.add(row["text"].lower())
        out.append(row)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", type=int, default=1200)
    parser.add_argument("--test", type=int, default=300)
    parser.add_argument("--out-dir", default="research/datasets")
    args = parser.parse_args()
    for pack, pools in PACKS.items():
        for name, n, seed, test in (("train", args.train, 11, False), ("test", args.test, 12, True)):
            rows = generate(pools, n, seed, test)
            path = os.path.join(args.out_dir, f"ai_made_{pack}_{name}.jsonl")
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                for i, row in enumerate(rows, 1):
                    f.write(json.dumps({"id": f"ai_{pack}_{name}_{i:04d}", **row}) + "\n")
            print(f"Wrote {len(rows)} messages to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
