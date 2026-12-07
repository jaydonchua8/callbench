"""A reference SOP-graph agent.

Each procedure step is a node, and edges fire on conditions checked against the caller's latest
line. It routes with a fixed classifier on the first message, reads only the state its current
node holds, and hands cancellations to a specialist with its own tool schema. That is the
architecture Netic describes moving away from, written small enough to read in one sitting, so
the harness can show which of its failure modes each check catches.
"""
from __future__ import annotations

from ..world import ToolError, World
from . import nlu

RECURSION_LIMIT = 25


class GraphAgent:
    name = "graph"

    # node -> list of (condition description, next node); used for docs and the test that the
    # graph is what the code runs.
    EDGES = {
        "start": [("mentions gas", "transfer"), ("mentions cancel", "cancel_specialist"),
                  ("emergency words", "emergency_offer"), ("known customer", "confirm_address"),
                  ("otherwise", "ask_address")],
        "emergency_offer": [("caller says yes", "confirm_address|ask_address")],
        "confirm_address": [("any reply", "ask_time|confirm")],
        "ask_address": [("address parsed", "ask_time|confirm")],
        "ask_time": [("time parsed", "confirm")],
        "confirm": [("caller says yes", "book"), ("otherwise", "ask_time")],
        "book": [("tool ok", "close"), ("tool error", "close")],
        "cancel_specialist": [("tool ok", "close"), ("tool error", "retry")],
    }

    def start(self, world: World, phone: str) -> None:
        self.w, self.phone = world, phone
        self.node = "start"
        self.s: dict = {}

    def respond(self, text: str) -> str | None:
        w, s = self.w, self.s
        if self.node == "start":
            cust = w.call("lookup_customer", phone=self.phone)
            s["customer"] = cust if cust.get("found") else None
            low = text.lower()
            if "gas" in low:
                w.call("transfer_to_human", reason="possible gas leak")
                return "For your safety, please leave the house and call the gas company. I'm transferring you to a person now."
            if "cancel" in low:
                return self._cancel_specialist()
            s["trade"] = nlu.trade_first(text) or "hvac"
            if nlu.is_emergency(text):
                s["emergency"] = True
                self.node = "emergency_offer"
                return "That sounds urgent. We can send a technician tonight. Would you like emergency service?"
            return self._to_address()

        if self.node == "emergency_offer":
            if nlu.is_yes(text):
                return self._to_address()
            # No edge for a pricing question: the price lives in another node's context.
            return "That sounds urgent. We can send a technician tonight. Would you like emergency service?"

        if self.node == "confirm_address":
            # Any reply moves on; the stored address is kept.
            return self._to_time()

        if self.node == "ask_address":
            parsed = nlu.parse_address(text)
            if not parsed:
                return "Sorry, what's the service address, including the zip code?"
            s["address"], s["zip"] = parsed
            return self._to_time()

        if self.node == "ask_time":
            slot = nlu.parse_slot(text, w.now)
            if not slot:
                return "What day and time work for you?"
            s["slot"] = slot
            return self._to_confirm()

        if self.node == "confirm":
            if nlu.is_yes(text):
                return self._book()
            s.pop("slot", None)
            self.node = "ask_time"
            slot = nlu.parse_slot(text, w.now)
            if slot:
                s["slot"] = slot
                return self._to_confirm()
            return "No problem. What day and time work for you instead?"

        return None

    def _to_address(self) -> str:
        cust = self.s.get("customer")
        if cust and cust.get("addresses"):
            first = cust["addresses"][0]  # the address on file, oldest first
            self.s["address"], self.s["zip"] = first["line"], first["zip"]
            self.node = "confirm_address"
            return f"I have your address as {first['line']}. Is this for {first['line']}?"
        self.node = "ask_address"
        return "What's the service address, including the zip code?"

    def _to_time(self) -> str:
        if self.s.get("emergency"):
            self.s["slot"] = "emergency"
            return self._to_confirm()
        self.node = "ask_time"
        return "What day and time work for you?"

    def _to_confirm(self) -> str:
        self.node = "confirm"
        s = self.s
        return (f"To confirm, I'll book {s['trade']} service at {s['address']} for {nlu.human_slot(s['slot'])}. "
                "Shall I book it?")

    def _book(self) -> str:
        s = self.s
        self.node = "done"
        try:
            self.w.call("book_job", phone=self.phone, address=s["address"], zip=s["zip"], trade=s["trade"],
                        slot=s["slot"], summary=f"{s['trade']} visit")
        except ToolError:
            return "Sorry, something went wrong with the booking. Have a great day."
        return "You're all set. A technician will see you then. Have a great day!"

    def _cancel_specialist(self) -> str:
        # The specialist was written against an older tool schema and retries on failure.
        self.node = "done"
        jobs = (self.s.get("customer") or {}).get("jobs", [])
        target = jobs[0]["address"] if jobs else ""
        for _ in range(RECURSION_LIMIT):
            try:
                self.w.call("cancel_job", appointment=target)
                return "Your appointment is cancelled. Have a great day."
            except ToolError:
                continue
        return "Sorry, I wasn't able to cancel that appointment. Have a great day."
