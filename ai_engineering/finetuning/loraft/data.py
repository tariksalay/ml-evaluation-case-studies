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
                "test": ["money left my account two times when I bought a {i}"]},
    "delivery": {"train": ["my {i} has not been shipped yet", "the parcel with the {i} is late",
                           "can you change the delivery address for my {i}", "tracking for my {i} is not moving"],
                 "val": ["the courier has not brought my {i}"],
                 "test": ["I am still waiting for the {i} I ordered to show up"]},
    "repair": {"train": ["the {i} makes a grinding noise", "my {i} stopped working on a ride",
                         "something is loose on the {i}", "I want to book a service for my {i}"],
               "val": ["the {i} is broken and needs the workshop"],
               "test": ["can a mechanic look at my {i}, it rattles"]},
    "warranty": {"train": ["is the crack on my {i} covered by warranty", "I want to claim warranty for the {i}",
                           "how long is the guarantee on the {i}", "the paint on the {i} peeled, is that covered"],
                 "val": ["does the guarantee include a faulty {i}"],
                 "test": ["will you replace the {i} for free under the guarantee"]},
    "account": {"train": ["I cannot log in to see my {i} order", "please delete my account and the {i} history",
                          "change the email on the account I used for the {i}", "password reset does not work"],
                "val": ["my profile is locked and I need the {i} receipt"],
                "test": ["the site will not let me sign in to check the {i}"]},
}
URGENCY = {
    "high": {"train": ["this is urgent", "I need it today", "it is dangerous to ride"],
             "val": ["please hurry, it is urgent"], "test": ["I need an answer today, it is urgent"]},
    "normal": {"train": ["please help", "can you check", "let me know what to do"],
               "val": ["could you look into it"], "test": ["what are the next steps"]},
    "low": {"train": ["no rush", "whenever you have time", "just curious"],
            "val": ["there is no hurry"], "test": ["answer whenever, no rush"]},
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
    return f"Classify the support ticket. Reply with JSON.\nTicket: {text}\nJSON:"


def completion_for(label: dict) -> str:
    return " " + json.dumps(label, sort_keys=True)
