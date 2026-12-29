"""Write synthetic support bot logs. `intent` is kept only to measure the clustering."""
import csv
import random
from pathlib import Path

INTENTS = {
    "returns": (["what is your return policy", "how long do i have to return an item", "can i send something back",
                 "return window for unused items"],
                "You can return unused items within 30 days of delivery.",
                "You can return anything within 60 days."),
    "shipping_fee": (["is shipping free", "how much does delivery cost", "what are the shipping fees",
                      "do i pay for postage"],
                     "Shipping is free over 75 euros, otherwise it costs 5.90 euros.",
                     "Shipping is always free."),
    "warranty_carbon": (["warranty on a carbon frame", "how long is my carbon frame covered",
                         "carbon frame guarantee period"],
                        "Carbon frames carry a 3 year warranty.", "Carbon frames carry a 5 year warranty."),
    "error_e42": (["display shows e42", "what does error e42 mean", "my ebike says e42"],
                  "E42 means battery communication failed. Reseat the battery and restart.",
                  "E42 means the motor overheated."),
    "tracking": (["where is my parcel", "how can i track my order", "track my delivery status"],
                 "Use the tracking link in your shipping email.", "Please wait a few weeks."),
    "tune_up": (["price of a basic tune up", "how much is a basic service", "what does the basic tune up cost"],
                "The basic tune up costs 45 euros.", "The basic tune up is free."),
    "gift_card": (["can i exchange a gift card for cash", "how long is a gift card valid",
                   "gift card expiry date"],
                  "Gift cards are valid for 24 months and cannot be exchanged for cash.",
                  "Gift cards never expire and can be paid out in cash."),
    "invoice": (["where is my invoice", "i need a vat invoice", "send me the receipt for my purchase"],
                "A VAT invoice is emailed when the parcel ships.", "We do not issue invoices."),
}
OPENERS = ["", "", "hi, ", "hello ", "quick question: ", "hey, "]
CLOSERS = ["", "", "?", " please", " thanks", "??"]


def rows(n=600, seed=7):
    rng = random.Random(seed)
    names, weights = list(INTENTS), [24, 20, 12, 8, 14, 9, 6, 7]
    for i in range(n):
        intent = rng.choices(names, weights)[0]
        prompts, right, wrong = INTENTS[intent]
        bad = rng.random() < (0.30 if intent in ("returns", "warranty_carbon") else 0.08)
        feedback = rng.choices([-1, 0, 1], [70, 25, 5] if bad else [3, 57, 40])[0]
        prompt = rng.choice(OPENERS) + rng.choice(prompts) + rng.choice(CLOSERS)
        yield {"id": i, "prompt": prompt, "response": wrong if bad else right,
               "feedback": feedback, "intent": intent}


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "data" / "production_logs.csv"
    data = list(rows())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)
    print(f"{len(data)} rows -> {path.name}")
