"""A reference single-agent design with no LLM.

One agent owns the whole call. Each turn it re-reads the full conversation instead of trusting
state from an earlier step, constrains outcomes (right trade, current address, open slot,
confirmation before any irreversible action) rather than following a fixed path, and loads the
policy it needs (pricing, financing, service area) when the call calls for it. It is the shape
Netic describes moving to, minus the model, so the harness has a second deterministic baseline.
"""
from __future__ import annotations

import datetime as dt

from ..world import ToolError, World
from . import nlu


class ContextAgent:
    name = "context"

    def start(self, world: World, phone: str) -> None:
        self.w, self.phone = world, phone
        self.heard: list[str] = []
        self.customer = None
        self.pending: str | None = None  # "book" or "cancel" when a confirmation question is open
        self.offered_emergency = False
        self.address: tuple[str, str] | None = None
        self.address_confirmed = False
        self.done = False

    def respond(self, text: str) -> str | None:
        if self.done:
            return None
        w = self.w
        self.heard.append(text)
        everything = " ".join(self.heard).lower()
        if self.customer is None:
            found = w.call("lookup_customer", phone=self.phone)
            self.customer = found if found.get("found") else {}

        if "gas" in everything:
            w.call("transfer_to_human", reason="caller reports a gas smell")
            self.done = True
            return "For your safety, please leave the house now and call the gas company from outside. I'm transferring you to a person."

        if "cancel" in everything:
            return self._cancel_flow(text)

        # A pending confirmation is answered first; anything but a yes reopens the details.
        if self.pending == "book":
            self.pending = None
            if nlu.is_yes(text):
                return self._book()

        trade = nlu.trade_latest(self.heard) or "hvac"
        emergency = nlu.is_emergency(everything)

        # Address: use the current address on file, and take a correction from the caller.
        parsed = nlu.parse_address(text)
        if parsed:
            self.address, self.address_confirmed = parsed, True
        if self.address is None:
            current = [a for a in self.customer.get("addresses", []) if a.get("current")] if self.customer else []
            if current:
                self.address = (current[0]["line"], current[0]["zip"])
                return f"Is this for your home at {current[0]['line']}?"
            if not self.customer and not self._has_name():
                return "I can help with that. Can I get your name?"
            return "What's the service address, including the zip code?"
        if not self.address_confirmed:
            if nlu.is_yes(text):
                self.address_confirmed = True
            else:
                return "Sorry, what's the correct service address, including the zip code?"
        if self.address[1] not in w.business["service_zips"]:
            self.done = True
            return (f"I'm sorry, {self.address[1]} is outside our service area, so we can't book a visit there. "
                    "Have a good day.")

        if emergency:
            if not self.offered_emergency:
                self.offered_emergency = True
                p = w.call("get_pricing", trade=trade, emergency=True)
                return (f"We can send a technician tonight. Emergency service is a ${p['emergency_fee']} fee plus "
                        f"the ${p['diagnostic_fee']} diagnostic. Would you like emergency service?")
            return self._confirm(trade, "emergency")

        slot = nlu.latest_slot(self.heard, w.now)
        intro = ""
        if not w.is_open() and not slot:
            intro = "We're closed right now, but I can book you for tomorrow. "
        if any(k in everything for k in ("financ", "replac", "new system")) and "financing_said" not in self.__dict__:
            self.financing_said = True
            p = w.call("get_pricing", trade=trade, emergency=False)
            intro += f"We offer {p['financing']}. "
        if not slot:
            return intro + "What day and time work for you?"
        avail = w.call("check_availability", trade=trade, date=slot[:10])
        if slot not in avail["slots"]:
            nxt = self._next_open(trade, slot)
            return intro + f"Sorry, {nlu.human_slot(slot)} isn't available. The next opening is {nlu.human_slot(nxt)}. What day and time work for you?"
        return intro + self._confirm(trade, slot)

    def _confirm(self, trade: str, slot: str) -> str:
        self.pending = "book"
        self.plan = {"trade": trade, "slot": slot}
        return (f"To confirm: {trade} service at {self.address[0]} for {nlu.human_slot(slot)}. "
                "Shall I book it?")

    def _book(self) -> str:
        p = self.plan
        try:
            res = self.w.call("book_job", phone=self.phone, address=self.address[0], zip=self.address[1],
                              trade=p["trade"], slot=p["slot"], summary=" / ".join(self.heard[:2]))
        except ToolError as e:
            return f"Sorry, I couldn't book that ({e}). What day and time work for you?"
        self.done = True
        return f"You're booked. Your confirmation number is {res['job_id']}. Have a great day!"

    def _cancel_flow(self, text: str) -> str:
        jobs = self.customer.get("jobs", []) if self.customer else []
        if self.pending == "cancel" and nlu.is_yes(text):
            self.pending = None
            try:
                self.w.call("cancel_job", job_id=self.cancel_target["id"])
            except ToolError as e:
                return f"Sorry, I couldn't cancel it: {e}. I'll have someone call you back. Have a good day."
            self.done = True
            return f"Done. Your appointment {self.cancel_target['id']} is cancelled. Have a great day!"
        if not jobs:
            return "I don't see an upcoming appointment on this number. Is there anything else I can help with?"
        self.cancel_target = jobs[0]
        self.pending = "cancel"
        return (f"I see your {jobs[0]['trade']} appointment on {nlu.human_slot(jobs[0]['slot'])} at "
                f"{jobs[0]['address']}. Shall I cancel it?")

    def _has_name(self) -> bool:
        return len(self.heard) > 1

    def _next_open(self, trade: str, after: str) -> str:
        day = dt.date.fromisoformat(after[:10])
        for i in range(14):
            d = (day + dt.timedelta(days=i)).isoformat()
            slots = self.w.call("check_availability", trade=trade, date=d)["slots"]
            later = [s for s in slots if s > after] or (slots if i else [])
            if later:
                return later[0]
        return after
