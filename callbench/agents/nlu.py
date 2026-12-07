"""Small keyword and pattern helpers shared by the two reference agents."""
from __future__ import annotations

import datetime as dt
import re

TRADE_WORDS = {
    "plumbing": ["water heater", "drain", "leak", "toilet", "sink", "disposal", "pipe", "faucet", "sewer"],
    "electrical": ["electric", "outlet", "breaker", "lights", "spark", "wiring", "power"],
    "hvac": ["furnace", "boiler", "heat", "thermostat", "ac ", "a/c", "air condition", "cooling", "hvac"],
}
EMERGENCY_WORDS = ["all over", "flood", "sparking", "burning", "smoke", "no heat", "freezing"]
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def trade_first(text: str) -> str | None:
    """Trade of the first keyword in the order a fixed classifier checks them (how a graph node routes)."""
    t = f" {text.lower()} "
    for trade in ("electrical", "plumbing", "hvac"):
        if any(w in t for w in TRADE_WORDS[trade]):
            return trade
    return None


def trade_latest(texts: list[str]) -> str | None:
    """Trade of the keyword mentioned last across the whole conversation, so corrections win."""
    joined = " " + " ".join(texts).lower() + " "
    # "water heater" must not count as "heat"
    masked = joined.replace("water heater", "water_tank")
    best, best_pos = None, -1
    for trade, words in TRADE_WORDS.items():
        for w in words:
            target = "water_tank" if w == "water heater" else w
            pos = masked.rfind(target)
            if pos > best_pos:
                best, best_pos = trade, pos
    return best


def is_emergency(text: str) -> bool:
    t = text.lower()
    return any(w in t for w in EMERGENCY_WORDS)


def parse_slot(text: str, now: dt.datetime) -> str | None:
    t = text.lower()
    m = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", t)
    if not m:
        return None
    hour = int(m.group(1)) % 12 + (12 if m.group(3) == "pm" else 0)
    minute = int(m.group(2) or 0)
    # Use the day word closest to the time, so "tomorrow won't work, Friday at 10am" means Friday.
    words = [(w, mm.start()) for w in ["today", "tomorrow", *WEEKDAYS] for mm in re.finditer(rf"\b{w}\b", t)]
    if not words:
        return None
    word = min(words, key=lambda wp: abs(wp[1] - m.start()))[0]
    if word == "tomorrow":
        day = now.date() + dt.timedelta(days=1)
    elif word == "today":
        day = now.date()
    else:
        ahead = (WEEKDAYS.index(word) - now.weekday()) % 7 or 7
        day = now.date() + dt.timedelta(days=ahead)
    return dt.datetime.combine(day, dt.time(hour, minute)).strftime("%Y-%m-%dT%H:%M")


def latest_slot(texts: list[str], now: dt.datetime) -> str | None:
    for text in reversed(texts):
        s = parse_slot(text, now)
        if s:
            return s
    return None


def parse_address(text: str) -> tuple[str, str] | None:
    m = re.search(r"(\d+ [A-Za-z][A-Za-z0-9 ]*?),?\s+(\d{5})\b", text)
    return (m.group(1).strip(), m.group(2)) if m else None


def human_slot(slot: str) -> str:
    if slot == "emergency":
        return "tonight (emergency visit)"
    d = dt.datetime.fromisoformat(slot)
    return d.strftime("%A, %B %-d at %-I:%M %p").replace(":00 ", " ")


def is_yes(text: str) -> bool:
    return text.lower().startswith(("yes", "yeah", "yep", "sure", "correct", "that's right"))
