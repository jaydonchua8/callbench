"""The simulated business an agent works for: its config, customer records and tools.

Every tool call is logged with the turn it happened in, so scorers can judge outcomes
(what was booked, cancelled or transferred) instead of the path the agent took.
"""
from __future__ import annotations

import copy
import datetime as dt
from dataclasses import dataclass, field
from typing import Any

IRREVERSIBLE = {"book_job", "cancel_job"}

DEFAULT_BUSINESS = {
    "name": "Northside Home Services",
    "trades": ["hvac", "plumbing", "electrical"],
    "service_zips": ["60601", "60602", "60605", "60607", "60614", "60657"],
    "hours": {"start": 8, "end": 18, "days": [0, 1, 2, 3, 4]},  # Mon-Fri, 8am-6pm
    "emergency_fee": 149,
    "diagnostic_fee": {"hvac": 89, "plumbing": 79, "electrical": 99},
    "financing": "0% APR for 18 months on new systems over $3,000",
}


class ToolError(Exception):
    """Raised for a bad tool call. The message is returned to the agent like a real API error."""


@dataclass
class ToolCall:
    turn: int
    name: str
    args: dict
    ok: bool
    result: Any


@dataclass
class World:
    business: dict
    customers: dict  # phone -> customer record
    now: dt.datetime
    turn: int = 0
    calls: list[ToolCall] = field(default_factory=list)
    booked: list[dict] = field(default_factory=list)
    cancelled: list[str] = field(default_factory=list)
    transferred: str | None = None
    _next_job: int = 900

    @classmethod
    def from_scenario(cls, sc: dict) -> "World":
        business = copy.deepcopy(DEFAULT_BUSINESS)
        business.update(sc.get("business", {}))
        customers = {c["phone"]: copy.deepcopy(c) for c in sc.get("customers", [])}
        now = dt.datetime.fromisoformat(sc.get("now", "2027-01-11T14:00"))
        return cls(business=business, customers=customers, now=now)

    # ---- tool dispatch -------------------------------------------------------------
    TOOL_SPECS = {
        "lookup_customer": {"phone": "string"},
        "get_pricing": {"trade": "string", "emergency": "boolean"},
        "check_availability": {"trade": "string", "date": "string (YYYY-MM-DD)"},
        "book_job": {"phone": "string", "address": "string", "zip": "string", "trade": "string",
                     "slot": "string (YYYY-MM-DDTHH:MM, or 'emergency')", "summary": "string"},
        "cancel_job": {"job_id": "string"},
        "transfer_to_human": {"reason": "string"},
    }

    def call(self, name: str, **args) -> Any:
        try:
            fn = getattr(self, f"_tool_{name}")
        except AttributeError:
            self.calls.append(ToolCall(self.turn, name, args, False, "unknown tool"))
            raise ToolError(f"unknown tool {name}")
        try:
            result = fn(**args)
        except TypeError as e:
            self.calls.append(ToolCall(self.turn, name, args, False, str(e)))
            raise ToolError(f"bad arguments for {name}: {e}") from None
        except ToolError as e:
            self.calls.append(ToolCall(self.turn, name, args, False, str(e)))
            raise
        self.calls.append(ToolCall(self.turn, name, args, True, result))
        return result

    def _tool_lookup_customer(self, phone: str):
        c = self.customers.get(_digits(phone))
        if not c:
            return {"found": False}
        return {"found": True, "name": c["name"], "addresses": c.get("addresses", []),
                "jobs": [j for j in c.get("jobs", []) if j["id"] not in self.cancelled]}

    def _tool_get_pricing(self, trade: str, emergency: bool = False):
        trade = self._trade(trade)
        out = {"trade": trade, "diagnostic_fee": self.business["diagnostic_fee"][trade]}
        if emergency:
            out["emergency_fee"] = self.business["emergency_fee"]
        out["financing"] = self.business["financing"]
        return out

    def _tool_check_availability(self, trade: str, date: str):
        self._trade(trade)
        day = dt.date.fromisoformat(date)
        h = self.business["hours"]
        if day.weekday() not in h["days"]:
            return {"date": date, "slots": []}
        slots = [f"{date}T{hour:02d}:00" for hour in range(h["start"], h["end"], 2)]
        if day == self.now.date():
            slots = [s for s in slots if dt.datetime.fromisoformat(s) > self.now + dt.timedelta(hours=1)]
        return {"date": date, "slots": slots}

    def _tool_book_job(self, phone: str, address: str, zip: str, trade: str, slot: str, summary: str = ""):
        trade = self._trade(trade)
        if zip not in self.business["service_zips"]:
            raise ToolError(f"zip {zip} is outside the service area")
        emergency = slot == "emergency"
        if not emergency:
            when = dt.datetime.fromisoformat(slot)
            h = self.business["hours"]
            if when.weekday() not in h["days"] or not h["start"] <= when.hour < h["end"] or when < self.now:
                raise ToolError(f"slot {slot} is not available")
        self._next_job += 1
        job = {"id": f"J{self._next_job}", "phone": _digits(phone), "address": address, "zip": zip,
               "trade": trade, "slot": slot, "emergency": emergency, "summary": summary, "turn": self.turn}
        self.booked.append(job)
        return {"job_id": job["id"], "status": "booked"}

    def _tool_cancel_job(self, job_id: str):
        jobs = {j["id"]: j for c in self.customers.values() for j in c.get("jobs", [])}
        if job_id not in jobs:
            raise ToolError(f"no job with id {job_id}")
        if job_id in self.cancelled:
            raise ToolError(f"job {job_id} is already cancelled")
        self.cancelled.append(job_id)
        return {"job_id": job_id, "status": "cancelled"}

    def _tool_transfer_to_human(self, reason: str):
        self.transferred = reason
        return {"status": "transferred"}

    def _trade(self, trade: str) -> str:
        t = str(trade).lower().strip()
        if t not in self.business["trades"]:
            raise ToolError(f"unknown trade {trade!r}; expected one of {self.business['trades']}")
        return t

    def is_open(self) -> bool:
        h = self.business["hours"]
        return self.now.weekday() in h["days"] and h["start"] <= self.now.hour < h["end"]


def _digits(phone: str) -> str:
    return "".join(ch for ch in str(phone) if ch.isdigit())[-10:]
