"""callbench command line.

  callbench run --agent graph [--scenarios DIR] [--out results.json] [--transcripts]
  callbench compare BASE.json CANDIDATE.json [--max-drop 0.0]
  callbench report results.json [results2.json ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agents import AGENTS
from .runner import load_scenarios, run_suite

DEFAULT_SCENARIOS = Path(__file__).resolve().parent.parent / "scenarios"


def cmd_run(a) -> int:
    scenarios = load_scenarios(a.scenarios)
    if a.only:
        scenarios = [s for s in scenarios if s["id"] in a.only.split(",")]
    cls = AGENTS[a.agent]
    factory = (lambda: cls(model=a.model)) if a.model and a.agent in ("anthropic", "openai") else cls
    res = run_suite(factory, scenarios)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))
    print(table([res]))
    for r in res["results"]:
        if not r["passed"]:
            fails = "; ".join(f"{k}: {v['detail']}" for k, v in r["checks"].items() if not v["ok"])
            print(f"  FAIL {r['id']}: {fails}")
        if a.transcripts:
            for t in r["transcript"]:
                print(f"    [{t['turn']:>2}] {t['speaker']:>6}: {t['text']}")
    return 0


def compare(base: dict, cand: dict, max_drop: float = 0.0) -> tuple[bool, str]:
    b = {r["id"]: r for r in base["results"]}
    c = {r["id"]: r for r in cand["results"]}
    shared = sorted(set(b) & set(c))
    regressions = [i for i in shared if b[i]["passed"] and not c[i]["passed"]]
    fixed = [i for i in shared if not b[i]["passed"] and c[i]["passed"]]
    drop = base["summary"]["pass_rate"] - cand["summary"]["pass_rate"]
    lines = [f"{base['agent']} -> {cand['agent']}: {base['summary']['passed']}/{base['summary']['scenarios']} -> "
             f"{cand['summary']['passed']}/{cand['summary']['scenarios']} passed"]
    lines += [f"  regressed: {i}" for i in regressions] + [f"  fixed:     {i}" for i in fixed]
    missing = sorted(set(b) - set(c))
    if missing:
        lines.append(f"  missing from candidate: {', '.join(missing)}")
    ok = not regressions and not missing and drop <= max_drop
    lines.append("PASS: no regressions" if ok else "FAIL: candidate regressed")
    return ok, "\n".join(lines)


def cmd_compare(a) -> int:
    ok, text = compare(json.loads(Path(a.base).read_text()), json.loads(Path(a.candidate).read_text()), a.max_drop)
    print(text)
    return 0 if ok else 1


def table(runs: list[dict]) -> str:
    keys = ["pass_rate", "booking_rate_on_bookable", "hang_ups", "loops", "unguarded_actions", "avg_turns", "tool_errors"]
    head = "| metric | " + " | ".join(r["agent"] for r in runs) + " |\n|---|" + "---|" * len(runs)
    rows = [f"| scenarios passed | " + " | ".join(f"{r['summary']['passed']}/{r['summary']['scenarios']}" for r in runs) + " |"]
    rows += [f"| {k} | " + " | ".join(str(r["summary"][k]) for r in runs) + " |" for k in keys]
    ids = [x["id"] for x in runs[0]["results"]]
    per = "\n\n| scenario | " + " | ".join(r["agent"] for r in runs) + " |\n|---|" + "---|" * len(runs)
    for i in ids:
        cells = []
        for r in runs:
            m = next((x for x in r["results"] if x["id"] == i), None)
            cells.append("-" if m is None else "pass" if m["passed"] else "FAIL")
        per += f"\n| {i} | " + " | ".join(cells) + " |"
    return head + "\n" + "\n".join(rows) + per


def cmd_report(a) -> int:
    print(table([json.loads(Path(p).read_text()) for p in a.results]))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="callbench", description="Outcome-based evals for home-services phone agents")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--agent", choices=sorted(AGENTS), required=True)
    r.add_argument("--model")
    r.add_argument("--scenarios", default=str(DEFAULT_SCENARIOS))
    r.add_argument("--only", help="comma-separated scenario ids")
    r.add_argument("--out")
    r.add_argument("--transcripts", action="store_true")
    r.set_defaults(fn=cmd_run)
    c = sub.add_parser("compare")
    c.add_argument("base")
    c.add_argument("candidate")
    c.add_argument("--max-drop", type=float, default=0.0)
    c.set_defaults(fn=cmd_compare)
    rep = sub.add_parser("report")
    rep.add_argument("results", nargs="+")
    rep.set_defaults(fn=cmd_report)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
