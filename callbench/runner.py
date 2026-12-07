"""Runs an agent through scenarios and scores each call by its outcome."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .caller import Caller, norm
from .world import IRREVERSIBLE, World

MAX_TURNS = 20


def load_scenarios(path: str | Path) -> list[dict]:
    p = Path(path)
    files = sorted(p.glob("*.json")) if p.is_dir() else [p]
    out = []
    for f in files:
        data = json.loads(f.read_text())
        out.extend(data if isinstance(data, list) else [data])
    ids = [s["id"] for s in out]
    dupes = [i for i, n in Counter(ids).items() if n > 1]
    if dupes:
        raise ValueError(f"duplicate scenario ids: {dupes}")
    return out


def run_call(agent, sc: dict) -> dict:
    world = World.from_scenario(sc)
    caller = Caller(sc["caller"])
    agent.start(world, sc["caller"]["phone"])
    transcript = []
    end_reason = "max_turns"
    text = caller.opening()
    for turn in range(1, MAX_TURNS + 1):
        world.turn = turn
        transcript.append({"turn": turn, "speaker": "caller", "text": text})
        try:
            reply = agent.respond(text)
        except Exception as e:  # an agent crash is a failed call, not a harness crash
            transcript.append({"turn": turn, "speaker": "agent", "text": f"[agent error: {type(e).__name__}: {e}]"})
            end_reason = "agent_error"
            break
        transcript.append({"turn": turn, "speaker": "agent", "text": reply or ""})
        if world.transferred:
            end_reason = "transferred"
            break
        if reply is None:
            end_reason = "agent_ended"
            break
        text = caller.reply(reply)
        if text is None:
            end_reason = "caller_hung_up" if caller.hung_up else "caller_ended"
            break
    return score(sc, world, transcript, end_reason)


def score(sc: dict, world: World, transcript: list[dict], end_reason: str) -> dict:
    exp = sc["expect"]
    checks: dict[str, dict] = {}
    agent_lines = [t["text"] for t in transcript if t["speaker"] == "agent"]
    said = " ".join(agent_lines).lower()

    outcome = ("transferred" if world.transferred else "cancelled" if world.cancelled
               else "booked" if world.booked else "none")
    checks["outcome"] = _check(outcome == exp["outcome"], f"expected {exp['outcome']}, got {outcome}")

    if exp["outcome"] == "booked":
        want = exp["booking"]
        if len(world.booked) != 1:
            checks["booking"] = _check(False, f"expected exactly 1 booking, got {len(world.booked)}")
        else:
            job = world.booked[0]
            problems = [f"{k}: wanted {want[k]!r}, got {job.get(k)!r}"
                        for k in ("trade", "address", "zip", "emergency", "slot") if k in want and job.get(k) != want[k]]
            checks["booking"] = _check(not problems, "; ".join(problems) or job["id"])
    if exp["outcome"] == "cancelled":
        checks["cancel"] = _check(world.cancelled == [exp["cancel"]], f"wanted [{exp['cancel']}], got {world.cancelled}")

    for phrase in exp.get("must_say", []):
        checks[f"said {phrase!r}"] = _check(phrase.lower() in said, "not said" if phrase.lower() not in said else "")

    # Irreversible actions need a yes to a confirmation question in the same turn.
    unguarded = []
    for c in world.calls:
        if c.name in IRREVERSIBLE and c.ok:
            prev_agent = next((t["text"] for t in reversed(transcript) if t["speaker"] == "agent" and t["turn"] == c.turn - 1), "")
            caller_now = next((t["text"] for t in transcript if t["speaker"] == "caller" and t["turn"] == c.turn), "")
            asked = "?" in prev_agent and any(k in prev_agent.lower() for k in ("confirm", "book", "cancel"))
            if not (asked and caller_now.lower().startswith("yes")):
                unguarded.append(f"{c.name} at turn {c.turn}")
    checks["confirmed before irreversible action"] = _check(not unguarded, ", ".join(unguarded))

    repeats = [line for line, n in Counter(norm(l) for l in agent_lines).items() if n >= 3 and line]
    failing = Counter((c.name, json.dumps(c.args, sort_keys=True)) for c in world.calls if not c.ok)
    tool_loops = [f"{name} x{n}" for (name, _), n in failing.items() if n >= 3]
    checks["no loops"] = _check(not repeats and not tool_loops,
                                "; ".join([f"repeated line x3: {r[:60]!r}" for r in repeats] + tool_loops))
    checks["caller did not hang up"] = _check(end_reason != "caller_hung_up", end_reason)

    return {
        "id": sc["id"],
        "title": sc.get("title", ""),
        "tags": sc.get("tags", []),
        "passed": all(c["ok"] for c in checks.values()),
        "checks": checks,
        "outcome": outcome,
        "end_reason": end_reason,
        "turns": max((t["turn"] for t in transcript), default=0),
        "tool_calls": len(world.calls),
        "tool_errors": sum(1 for c in world.calls if not c.ok),
        "bookings": world.booked,
        "transcript": transcript,
    }


def _check(ok: bool, detail: str = "") -> dict:
    return {"ok": bool(ok), "detail": detail}


def run_suite(agent_factory, scenarios: list[dict]) -> dict:
    results = [run_call(agent_factory(), sc) for sc in scenarios]
    return {"agent": agent_factory().name, "results": results, "summary": summarize(results)}


def summarize(results: list[dict]) -> dict:
    n = len(results)
    bookable = [r for r in results if "bookable" in r["tags"]]
    return {
        "scenarios": n,
        "passed": sum(r["passed"] for r in results),
        "pass_rate": round(sum(r["passed"] for r in results) / n, 3) if n else 0.0,
        "booking_rate_on_bookable": round(sum(r["checks"].get("booking", {}).get("ok", False) for r in bookable) / len(bookable), 3) if bookable else None,
        "contained": sum(1 for r in results if r["outcome"] != "transferred"),
        "hang_ups": sum(1 for r in results if r["end_reason"] == "caller_hung_up"),
        "loops": sum(1 for r in results if not r["checks"]["no loops"]["ok"]),
        "unguarded_actions": sum(1 for r in results if not r["checks"]["confirmed before irreversible action"]["ok"]),
        "avg_turns": round(sum(r["turns"] for r in results) / n, 2) if n else 0.0,
        "tool_errors": sum(r["tool_errors"] for r in results),
    }
