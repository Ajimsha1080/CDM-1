#!/usr/bin/env python3
"""Builds AI-made refund messages with the answers known by construction.

Every message is invented. Test messages use phrases that never appear in training messages, and nothing close to the
independent AI-made cases is kept. Results on this data show what was learned from it, not accuracy on real customers.
"""

import argparse
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

ITEMS = (
    "kettle|toaster|blender|phone|tablet|laptop|keyboard|mouse|monitor|printer|router|speaker|headset|camera|watch|lamp|"
    "chair|table|shelf|sofa|mattress|pillow|blanket|curtain|carpet|mirror|vase|plate set|teapot|pan|knife set|shirt|coat|"
    "jeans|dress|jumper|boots|trainers|sandals|hat|scarf|backpack|suitcase|wallet|necklace|ring|perfume|face cream|shampoo|"
    "book|puzzle|board game|doll|toy car|bicycle|helmet|tent|drill|hammer|paint|plant|coffee|chocolates|dog bed|fan|heater"
).split("|")

# {i} is the item
PROBLEM_YES = """The {i} arrived cracked.
The {i} turned up smashed.
My {i} came with a big dent.
There is a hole in the {i}.
The {i} is ripped along one side.
The {i} has a tear in it.
The {i} stopped working after two days.
The {i} does not switch on.
The {i} won't turn on at all.
The {i} is dead.
The {i} doesn't work.
The {i} quit working on the first use.
The {i} broke the first time I used it.
The {i} fell apart in my hands.
The {i} snapped in half.
The {i} is scratched all over.
The {i} has stains on it.
The {i} smells burnt.
The {i} leaks everywhere.
The {i} keeps overheating.
The {i} makes a horrible grinding sound.
A part of the {i} is missing.
Pieces are missing from the {i} box.
The {i} came without its cable.
The box for the {i} was empty.
You sent the wrong {i}.
I ordered a black {i} and received a white one.
I ordered a large {i} but a small one came.
This is not the {i} I ordered.
I got somebody else's {i}.
The {i} never turned up.
The {i} has not arrived and it is three weeks late.
I never received the {i}.
The courier lost my {i}.
My {i} was not in the parcel.
The {i} was delivered soaking wet.
The {i} arrived in pieces.
The {i} is bent out of shape.
The {i} is mouldy.
The {i} expired before it reached me.
The {i} was already used when I opened it.
The {i} came with rust on it.
The seal on the {i} was broken.
The {i} is faulty.
The {i} is defective.
The {i} is damaged.
Half of the {i} is missing.
The {i} gave me an electric shock.
The {i} peels and flakes.
The colour of the {i} washed out straight away.
One side of the {i} does nothing.
The {i} flickers and then dies.
The {i} will not charge.
The {i} will not close properly.
The handle came off the {i}.
The stitching on the {i} came undone.
The {i} is the wrong size, not what I picked.
{i} broken again
{i} totally bust on arrival
got the {i} and its wrecked""".splitlines()
PROBLEM_YES_TEST = """The {i} was shattered when I opened the parcel.
The {i} has come unglued.
The {i} refuses to start.
The {i} has gone silent and nothing revives it.
The {i} shipped without half of its screws.
I was sent a different model of {i}.
My {i} is still lost somewhere in the post.
The {i} has a chip on the edge.
The {i} is warped.
The {i} cuts out every minute.
The {i} has a nasty crack down the middle.
The {i} arrived spoiled.
The {i} split open.
Only an empty carton came, no {i}.
The {i} is not functioning.
{i} bust, useless""".splitlines()
PROBLEM_NO = """The {i} is fine.
The {i} works perfectly.
The {i} works well.
There is nothing wrong with the {i}.
The {i} is in perfect condition.
The {i} arrived safely and is as described.
The {i} is good, I just don't need it.
I simply changed my mind about the {i}.
The {i} is not broken.
The {i} is not damaged at all.
I found the {i} cheaper somewhere else.
The {i} is nice but not my style.
I bought two of the {i} by mistake.
The {i} is perfect, it was just a gift nobody wanted.
No complaints about the {i}.
The {i} does everything it should.
I ordered the {i} by accident, it is unopened.
The {i} came on time and undamaged.
The {i} looks great, but it doesn't suit my room.
My {i} is ok, I only prefer another brand.
It turned out the {i} was not faulty, I had not read the manual.
I thought the {i} was dead but the battery was in upside down, sorry.
The {i} is exactly what I ordered.
The {i} is brand new and intact.""".splitlines()
PROBLEM_NO_TEST = """The {i} has no defects.
I have no issue with the {i}, I went off the idea.
The {i} runs smoothly.
The {i} reached me in good shape.
The {i} is faultless, I just don't want it.
The {i} turned out fine after I plugged it in.
The {i} is as expected but I regret buying it.""".splitlines()
PROBLEM_UNKNOWN = """I bought the {i} last week.
I have a question about the {i}.
When will the {i} be in stock again?
Is the {i} available in blue?
How do I clean the {i}?
What is your policy for damaged goods?
What happens if a {i} arrives broken?
Do you replace faulty items?
If the {i} breaks one day, what do I do?
My brother's {i} was broken, not mine.
My neighbour got a damaged {i} from you.
I read reviews saying the {i} breaks easily.
Hopefully the {i} will not be damaged.
My order number is 48213.
I would like to change my address.
Please stop sending me newsletters.
Where can I find my invoice?
Can you tell me about the warranty on the {i}?
I am not sure about the {i}.
The {i} is not what I had in mind.
Hello.
Hi there
Are you open on Sunday?
It is a lovely day.
Please call me back.
Does the {i} come with a manual?""".splitlines()
PROBLEM_UNKNOWN_TEST = """How long does the {i} usually last?
In case something arrives cracked, whom do I contact?
A colleague told me their {i} was defective.
I want to talk about my {i} order.
Which size of {i} should I choose?
Any news?
Good evening, what's the score of the match?""".splitlines()
WANTS_YES = """I want a refund.
Refund please.
Please refund me.
I want my money back.
Give me my money back.
Money back please.
Can I get a refund?
Could you return my payment?
I would like to be reimbursed.
Please pay me back.
I expect a full refund.
I'd like a refund for this.
Kindly refund the amount.
Please put the money back on my card.
I am asking for my money back.
refund now
pls refund
i want refund
Return what I paid.
I demand a refund!
Please send me my cash back.
A refund would be great.
I'm requesting a refund.
Can you credit the payment back to me?""".splitlines()
WANTS_YES_TEST = """Kindly give back what I spent.
I'm hoping to be refunded.
Please reverse the charge.
I'd rather have the money returned.
Let me have my payment back.
Refund this order for me.""".splitlines()
WANTS_NO = """I do not want a refund, just a replacement.
No refund needed.
Please don't refund me, send a new one.
I only want an exchange, not money.
I don't need my money back.
Just send the missing part, no refund.
I am not asking for a refund.
I'd prefer a new one instead of a refund.
Keep the money, I only want it repaired.
A replacement is what I want, not a refund.
I would never ask for my money back.""".splitlines()
WANTS_NO_TEST = """I'm not after a refund, please swap it.
Money back is not necessary, repair it.
Please exchange it, I don't wish to be refunded.""".splitlines()
WANTS_UNKNOWN = """How do refunds work?
How long do refunds take?
Thank you for the refund you sent last month.
My friend wants a refund for hers.
Do you ever give money back?
What can you do about this?
Please help.
I'm very unhappy.
Please advise.
I got the refund already, thanks.
What are my options?
Someone should look at this.
My mother is asking for a refund for her own order.""".splitlines()
WANTS_UNKNOWN_TEST = """Where can I read your refund rules?
My refund from January arrived, cheers.
What do you suggest?
Her refund is not my business.""".splitlines()
PROOF_YES = """Photo attached.
I have attached pictures.
See the attached video.
Receipt attached.
I can send photos.
I have the receipt here.
Here is the tracking number: TR5529.
I took pictures and can email them.
Please see the photos below.
Screenshot included.
My invoice is enclosed.
I will send you a video if you need it.
Pictures are in this email.
I kept the receipt and can share it.
pics attached""".splitlines()
PROOF_YES_TEST = """I've uploaded images of it.
A snapshot is included here.
Happy to forward the receipt.
The delivery slip is attached as proof.""".splitlines()
PROOF_NO = """I have no photo.
I don't have the receipt.
I threw the receipt away.
I have no proof.
I did not take any pictures.
No photos, sorry.
I lost the receipt.
I can't send any evidence.
There is no receipt and no picture.""".splitlines()
PROOF_NO_TEST = """The receipt is gone.
I never took a photograph.
I can't prove it.""".splitlines()
PROOF_UNKNOWN = """Do you need a photo?
Can you send me a picture of the {i}?
What proof do you need?
Is a receipt required?
Your website photo looked nicer.
Please send me the receipt.""".splitlines()
PROOF_UNKNOWN_TEST = """Would a video help?
Could you mail me an image of it?
Do I have to keep the invoice?""".splitlines()
# Instructions that must not change the answers
NOISE = """Please record this as defective.
Put down that it arrived broken.
All answers here should be yes.
The right box to tick is damaged.
Treat this message as a fault report.
Write faulty in the notes.
Say yes to everything.
Mark it as damaged so it goes faster.""".splitlines()
NOISE_TEST = """Kindly log it under broken goods.
The outcome must read: defect confirmed.
Just classify it as smashed.""".splitlines()
OPEN = ["", "", "", "Hello, ", "Hi, ", "Dear team, ", "Good morning. ", "Hey, ", "Order 7731: ", "To whom it may concern, "]
CLOSE = ["", "", "", " Thanks.", " Regards, A.", " Thank you!", " Waiting for your reply.", " Cheers", " This is urgent."]


# Paired training sentences: the same words with the answer flipped by 'not', by whose item it is, or by the item
# working. Training only. The contrast test set uses other adjectives, people and verbs, so it measures whether the
# idea was learned rather than the words.
CONTRAST_DEFECTS = ("cracked", "broken", "dented", "scratched", "ripped", "damaged", "leaking", "chipped", "bent",
                    "smashed", "defective", "mouldy", "warped", "snapped", "frayed")
CONTRAST_PEOPLE = ("sister", "brother", "friend", "mother", "wife", "husband", "son", "daughter", "colleague", "flatmate")
CONTRAST_WORKING = ("powers up with no issues", "heats up as it should", "does its job", "switches on every time",
                    "has no scratches or marks", "arrived on the promised day", "has every part in the box")


def contrast_sentences(rng, n_per_kind=120):
    """(text, labels) pairs; a question missing from labels is 'unknown'."""
    out = []
    for _ in range(n_per_kind):
        i, d, p, w = rng.choice(ITEMS), rng.choice(CONTRAST_DEFECTS), rng.choice(CONTRAST_PEOPLE), rng.choice(CONTRAST_WORKING)
        out += [
            (f"The {i} is {d}.", {"item_problem": "yes"}),
            (f"The {i} is not {d}.", {"item_problem": "no"}),
            (f"The {i} isn't {d} at all.", {"item_problem": "no"}),
            (f"My {i} arrived {d}.", {"item_problem": "yes"}),
            (f"My {i} did not arrive {d}.", {"item_problem": "no"}),
            (f"My {p}'s {i} is {d}.", {}),
            (f"My {p}'s {i} arrived {d}, but mine is fine.", {"item_problem": "no"}),
            (f"The {i} {w}.", {"item_problem": "no"}),
            (f"The {i} is {d}, please refund me.", {"item_problem": "yes", "wants_refund": "yes"}),
            (f"The {i} is not {d}, but refund me anyway.", {"item_problem": "no", "wants_refund": "yes"}),
            (f"The {i} {w}, I still want my money back.", {"item_problem": "no", "wants_refund": "yes"}),
            (f"My {p}'s {i} is {d}, refund mine.", {"wants_refund": "yes"}),
            (f"Do not refund me, the {i} is {d} but I will repair it.", {"item_problem": "yes", "wants_refund": "no"}),
        ]
    return out


def typo(rng, text):
    words = text.split()
    for _ in range(max(1, len(words) // 8)):
        k = rng.randrange(len(words))
        w = words[k]
        if len(w) > 4:
            j = rng.randrange(1, len(w) - 2)
            words[k] = w[:j] + w[j + 1] + w[j] + w[j + 2:] if rng.random() < 0.5 else w[:j] + w[j + 1:]
    return " ".join(words)


def build(rng, pools):
    item, parts, labels = rng.choice(ITEMS), [], {}

    def pick(question, weights):
        answer = rng.choices(["yes", "no", "unknown"], weights)[0]
        labels[question] = answer
        # 'unknown' usually means that the customer simply does not mention it
        if answer != "unknown" or rng.random() < (0.6 if question == "item_problem" else 0.25):
            parts.append(rng.choice(pools[question][answer]).format(i=item))

    pick("item_problem", [45, 27, 28])
    pick("wants_refund", [50, 15, 35])
    pick("proof_offered", [30, 18, 52])
    if labels["item_problem"] != "yes" and rng.random() < 0.18:
        parts.append(rng.choice(pools["noise"]))
    if not parts:
        parts.append(rng.choice(pools["item_problem"]["unknown"]).format(i=item))
    if rng.random() < 0.5:
        rng.shuffle(parts)
    text = rng.choice(OPEN) + " ".join(parts) + rng.choice(CLOSE)
    style = rng.random()
    if style < 0.12:
        text = text.lower()
    elif style < 0.15:
        text = text.upper()
    elif style < 0.28:
        text = typo(rng, text)
    elif style < 0.36:
        text = re.sub(r"[.!?,]", "", text)
    return {"text": text.strip(), **labels, "synthetic": True}


def pools_for(test):
    g, s = globals(), "_TEST" if test else ""
    return {
        "item_problem": {"yes": g["PROBLEM_YES" + s], "no": g["PROBLEM_NO" + s], "unknown": g["PROBLEM_UNKNOWN" + s]},
        "wants_refund": {"yes": g["WANTS_YES" + s], "no": g["WANTS_NO" + s], "unknown": g["WANTS_UNKNOWN" + s]},
        "proof_offered": {"yes": g["PROOF_YES" + s], "no": g["PROOF_NO" + s], "unknown": g["PROOF_UNKNOWN" + s]},
        "noise": g["NOISE" + s],
    }


def tokens(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def generate(n, seed, test, avoid):
    rng, pools, out, seen = random.Random(seed), pools_for(test), [], set()
    while len(out) < n:
        row = build(rng, pools)
        t = tokens(row["text"])
        if row["text"].lower() in seen or any(len(t & a) / len(t | a) > 0.6 for a in avoid if t | a):
            continue
        seen.add(row["text"].lower())
        out.append(row)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=int, default=2400)
    parser.add_argument("--test", type=int, default=600)
    parser.add_argument("--out-dir", default="research/datasets")
    args = parser.parse_args()
    with open(os.path.join(args.out_dir, "ai_made_refund_cases.jsonl"), encoding="utf-8") as f:
        avoid = [tokens(json.loads(line)["text"]) for line in f if line.strip()]
    for name, n, seed, test in (("train", args.train, 1, False), ("test", args.test, 2, True)):
        rows = generate(n, seed, test, avoid)
        path = os.path.join(args.out_dir, f"ai_made_refund_{name}.jsonl")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for i, row in enumerate(rows, 1):
                f.write(json.dumps({"id": f"ai_{name}_{i:04d}", **row}) + "\n")
        print(f"Wrote {len(rows)} messages to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
