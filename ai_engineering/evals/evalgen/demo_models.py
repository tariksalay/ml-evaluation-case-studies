"""Two simulated model versions. v2 has two mistakes planted so the gate has something to catch."""
import re

ANSWERS = [
    (r"return|send something back", "You can return unused items within 30 days of delivery."),
    (r"shipping|delivery cost|postage", "Shipping is free over 75 euros, otherwise it costs 5.90 euros."),
    (r"carbon", "Carbon frames carry a 3 year warranty."),
    (r"e42", "E42 means battery communication failed. Reseat the battery and restart."),
    (r"parcel|track", "Use the tracking link in your shipping email."),
    (r"tune up|basic service", "The basic tune up costs 45 euros."),
    (r"gift card", "Gift cards are valid for 24 months and cannot be exchanged for cash."),
    (r"invoice|receipt", "A VAT invoice is emailed when the parcel ships."),
]
PLANTED = {r"return|send something back": "You can return unused items within 14 days of delivery.",
           r"shipping|delivery cost|postage": "Shipping is free over 50 euros."}


def v1(prompt: str) -> str:
    return next((a for p, a in ANSWERS if re.search(p, prompt)), "I am not sure.")


def v2(prompt: str) -> str:
    return next((a for p, a in PLANTED.items() if re.search(p, prompt)), v1(prompt))
