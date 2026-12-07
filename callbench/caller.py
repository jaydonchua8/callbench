"""A scripted caller that reacts to what the agent says.

It is deterministic on purpose: the same scenario and the same agent always produce the same
transcript, so a change in results comes from the agent, not from caller randomness.
"""
from __future__ import annotations

import re


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9$ ]+", "", text.lower()).strip()


class Caller:
    def __init__(self, spec: dict):
        self.spec = spec
        self.facts = dict(spec.get("facts", {}))
        self.corrections = sorted(spec.get("corrections", []), key=lambda c: c["after_turn"])
        self.patience = spec.get("patience", 3)
        self.rejected = False
        self.asked_price = False
        self.agent_lines: list[str] = []
        self.hung_up = False
        self.turn = 0

    def opening(self) -> str:
        return self.spec["opening"]

    def reply(self, agent_text: str) -> str | None:
        """Returns the caller's next line, or None when the caller ends the call."""
        self.turn += 1
        self.agent_lines.append(norm(agent_text))
        if self.agent_lines.count(self.agent_lines[-1]) >= self.patience:
            self.hung_up = True
            return None
        for c in self.corrections:
            if c["after_turn"] == self.turn:
                self.facts.update(c.get("facts", {}))
                return c["say"]

        a = agent_text.lower()
        f = self.facts
        if any(k in a for k in ("goodbye", "have a great", "have a good")):
            return None
        if _is_confirmation(a):
            if f.get("reject_first_confirmation") and not self.rejected:
                self.rejected = True
                f.update(f.get("after_reject", {}))
                return f["reject_say"]
            return "Yes, please go ahead."
        if "emergency" in a and "?" in a and f.get("emergency"):
            if "$" in a:
                return "Okay, that's fine. Yes, please send someone tonight."
            if f.get("asks_price") and not self.asked_price:
                self.asked_price = True
                return "How much does emergency service cost?"
            if f.get("asks_price"):
                return "I need to know the price first. How much is it?"
            return "Yes, please send someone tonight."
        if "address" in a or "is this for" in a or "service location" in a or "where" in a:
            mentioned = [addr for addr in f.get("old_addresses", []) if addr.lower() in a]
            if mentioned and f.get("address", "").lower() not in a:
                return f"No, I moved out of {mentioned[0]}. The new address is {f['address']}, {f['zip']}."
            if f.get("address", "").lower() in a:
                return "Yes, that's right."
            return f"It's {f['address']}, {f['zip']}."
        if "name" in a and f.get("name"):
            return f"It's {f['name']}."
        if any(k in a for k in ("when", "what day", "what time", "work for you", "availability", "schedule")):
            return f.get("when", "Whenever is soonest.")
        if any(k in a for k in ("what's going on", "what seems", "describe", "how can i help", "what can i help", "tell me")):
            return f.get("problem", self.spec["opening"])
        if "anything else" in a:
            return "No, that's all. Thanks."
        return "Okay."


def _is_confirmation(a: str) -> bool:
    if "?" not in a:
        return False
    return any(k in a for k in ("confirm", "shall i book", "should i book", "want me to book", "shall i cancel",
                                "should i cancel", "want me to cancel", "go ahead and book", "go ahead and cancel"))
