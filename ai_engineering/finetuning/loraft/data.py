"""Synthetic support tickets labelled with category and priority.

Each split uses its own sentence templates, so a model cannot score well by memorising wording.
"""
import json
import random

ITEMS = ["helmet", "city bike", "e-bike battery", "brake set", "bike lock", "saddle", "front wheel"]
TOPICS = {
    "billing": {"train": ["I was charged twice for the {i}", "the invoice for my {i} shows the wrong amount",
                          "my refund for the {i} has not arrived", "why is there an extra fee on the {i}"],
                "val": ["the price on my bill for the {i} is not what I agreed"],
                "test": ["money left my account two times when I bought a {i}",
                         "you took more than the advertised price for the {i}",
                         "I returned the {i} but never got my money back",
                         "my card statement lists a payment for a {i} I do not recognise",
                         "can I get a corrected receipt, the total for the {i} is off"]},
    "delivery": {"train": ["my {i} has not been shipped yet", "the parcel with the {i} is late",
                           "can you change the delivery address for my {i}", "tracking for my {i} is not moving"],
                 "val": ["the courier has not brought my {i}"],
                 "test": ["I am still waiting for the {i} I ordered to show up",
                          "the box arrived but the {i} was not inside",
                          "the driver left my {i} at the wrong house",
                          "when will the {i} reach me",
                          "I moved, so please send the {i} to my new flat"]},
    "repair": {"train": ["the {i} makes a grinding noise", "my {i} stopped working on a ride",
                         "something is loose on the {i}", "I want to book a service for my {i}"],
               "val": ["the {i} is broken and needs the workshop"],
               "test": ["can a mechanic look at my {i}, it rattles",
                        "the {i} got bent in a fall and I need it fixed",
                        "my {i} squeaks every time I use it",
                        "do you have a free slot to tune up the {i}",
                        "the {i} keeps slipping out of place"]},
    "warranty": {"train": ["is the crack on my {i} covered by warranty", "I want to claim warranty for the {i}",
                           "how long is the guarantee on the {i}", "the paint on the {i} peeled, is that covered"],
                 "val": ["does the guarantee include a faulty {i}"],
                 "test": ["will you replace the {i} for free under the guarantee",
                          "the {i} failed after five months, does the maker pay",
                          "is a manufacturing defect on the {i} still protected",
                          "what does your two year cover include for a {i}",
                          "I kept the receipt, can the faulty {i} be swapped at no cost"]},
    "account": {"train": ["I cannot log in to see my {i} order", "please delete my account and the {i} history",
                          "change the email on the account I used for the {i}", "password reset does not work"],
                "val": ["my profile is locked and I need the {i} receipt"],
                "test": ["the site will not let me sign in to check the {i}",
                         "how do I update the phone number on my profile",
                         "the reset link never reaches my inbox",
                         "I have two profiles, please merge them so the {i} order is in one",
                         "remove my personal data from your system"]},
}
URGENCY = {
    "high": {"train": ["this is urgent", "I need it today", "it is dangerous to ride"],
             "val": ["please hurry, it is urgent"],
             "test": ["I need an answer today, it is urgent", "this cannot wait", "act on it immediately please"]},
    "normal": {"train": ["please help", "can you check", "let me know what to do"],
               "val": ["could you look into it"],
               "test": ["what are the next steps", "I would like an update", "thanks for looking at this"]},
    "low": {"train": ["no rush", "whenever you have time", "just curious"],
            "val": ["there is no hurry"],
            "test": ["answer whenever, no rush", "it can wait until next month", "only wondering"]},
}


def generate(split: str, n: int, seed: int = 13) -> list[dict]:
    rng = random.Random(f"{seed}-{split}")
    rows = []
    for _ in range(n):
        category, priority = rng.choice(list(TOPICS)), rng.choice(list(URGENCY))
        issue = rng.choice(TOPICS[category][split]).format(i=rng.choice(ITEMS))
        text = f"{issue}, {rng.choice(URGENCY[priority][split])}."
        rows.append({"text": text, "label": {"category": category, "priority": priority}})
    return rows


def prompt_for(text: str) -> str:
    # The allowed labels are in the prompt, so the untouched base model gets a fair chance.
    return ("Classify the support ticket. Reply with JSON only, with the keys category and priority.\n"
            f"category: one of {', '.join(TOPICS)}\npriority: one of {', '.join(URGENCY)}\n"
            f"Ticket: {text}")


def completion_for(label: dict) -> str:
    return " " + json.dumps(label, sort_keys=True)
