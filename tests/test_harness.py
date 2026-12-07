import json
import subprocess
import sys
import unittest
from pathlib import Path

from callbench.agents import ContextAgent, GraphAgent
from callbench.agents import nlu
from callbench.caller import Caller
from callbench.runner import load_scenarios, run_call, run_suite
from callbench.world import ToolError, World
from callbench.cli import compare

ROOT = Path(__file__).resolve().parent.parent
SCENARIOS = load_scenarios(ROOT / "scenarios")
BY_ID = {s["id"]: s for s in SCENARIOS}


class Scripted:
    """An agent that replays fixed lines and tool calls, for testing the scorer directly."""
    name = "scripted"

    def __init__(self, steps):
        self.steps = list(steps)

    def start(self, world, phone):
        self.w = world

    def respond(self, text):
        step = self.steps.pop(0) if self.steps else ("Have a great day.", [])
        line, calls = step
        for name, args in calls:
            try:
                self.w.call(name, **args)
            except ToolError:
                pass
        return line


BOOK = ("book_job", {"phone": "3125550101", "address": "2210 N Clark St", "zip": "60614", "trade": "hvac", "slot": "2027-01-12T10:00"})


class WorldTests(unittest.TestCase):
    def setUp(self):
        self.w = World.from_scenario(BY_ID["hvac-standard"])

    def test_lookup_and_unknown_customer(self):
        self.assertTrue(self.w.call("lookup_customer", phone="(312) 555-0101")["found"])
        self.assertFalse(self.w.call("lookup_customer", phone="3125550000")["found"])

    def test_availability_respects_hours_weekends_and_now(self):
        self.assertEqual(self.w.call("check_availability", trade="hvac", date="2027-01-16")["slots"], [])
        today = self.w.call("check_availability", trade="hvac", date="2027-01-11")["slots"]
        self.assertEqual(today, ["2027-01-11T16:00"])  # 14:00 now, needs an hour of notice

    def test_booking_rules(self):
        with self.assertRaisesRegex(ToolError, "outside the service area"):
            self.w.call("book_job", phone="1", address="x", zip="60610", trade="hvac", slot="2027-01-12T10:00")
        with self.assertRaisesRegex(ToolError, "not available"):
            self.w.call("book_job", phone="1", address="x", zip="60614", trade="hvac", slot="2027-01-16T10:00")
        with self.assertRaisesRegex(ToolError, "unknown trade"):
            self.w.call("book_job", phone="1", address="x", zip="60614", trade="roofing", slot="emergency")
        with self.assertRaisesRegex(ToolError, "bad arguments"):
            self.w.call("cancel_job", appointment="x")
        self.assertEqual(self.w.call("book_job", phone="1", address="x", zip="60614", trade="HVAC", slot="emergency")["status"], "booked")
        self.assertEqual([c.ok for c in self.w.calls], [False, False, False, False, True])


class ScorerTests(unittest.TestCase):
    sc = BY_ID["hvac-standard"]

    def test_booking_without_confirmation_is_flagged(self):
        r = run_call(Scripted([("Booked you for tomorrow at 10am. Have a great day.", [BOOK])]), self.sc)
        self.assertTrue(r["checks"]["booking"]["ok"])
        self.assertFalse(r["checks"]["confirmed before irreversible action"]["ok"])
        self.assertFalse(r["passed"])

    def test_confirmed_booking_passes(self):
        r = run_call(Scripted([("What day and time work for you?", []),
                               ("To confirm, hvac tomorrow at 10am at 2210 N Clark St. Shall I book it?", []),
                               ("You're booked. Have a great day.", [BOOK])]), self.sc)
        self.assertTrue(r["passed"], r["checks"])

    def test_repeated_line_makes_caller_hang_up_and_counts_as_loop(self):
        r = run_call(Scripted([("Could you say that again?", [])] * 5), self.sc)
        self.assertEqual(r["end_reason"], "caller_hung_up")
        self.assertFalse(r["checks"]["no loops"]["ok"])

    def test_repeated_failing_tool_call_counts_as_loop(self):
        bad = ("cancel_job", {"job_id": "J000"})
        r = run_call(Scripted([("One moment.", [bad, bad, bad])]), self.sc)
        self.assertIn("cancel_job x3", r["checks"]["no loops"]["detail"])

    def test_agent_crash_is_a_failed_call(self):
        class Boom(Scripted):
            def respond(self, text):
                raise RuntimeError("model timeout")
        r = run_call(Boom([]), self.sc)
        self.assertEqual(r["end_reason"], "agent_error")
        self.assertFalse(r["passed"])


class CallerTests(unittest.TestCase):
    def test_corrects_a_stale_address(self):
        c = Caller(BY_ID["moved-address"]["caller"])
        self.assertIn("1450 W Belmont Ave", c.reply("Is this for 88 W Lake St?"))

    def test_asks_price_until_told(self):
        c = Caller(BY_ID["emergency-pricing"]["caller"])
        self.assertIn("How much", c.reply("We can come tonight. Would you like emergency service?"))
        self.assertTrue(c.reply("It's a $149 fee. Would you like emergency service?").startswith("Okay"))


class NluTests(unittest.TestCase):
    now = World.from_scenario(BY_ID["hvac-standard"]).now  # Monday 2027-01-11 14:00

    def test_slots(self):
        self.assertEqual(nlu.parse_slot("Tomorrow at 10am works.", self.now), "2027-01-12T10:00")
        self.assertEqual(nlu.parse_slot("Monday at 10am then.", self.now), "2027-01-18T10:00")
        self.assertEqual(nlu.parse_slot("Actually, tomorrow won't work. Can you do Friday at 10am?", self.now), "2027-01-15T10:00")
        self.assertIsNone(nlu.parse_slot("sometime soon", self.now))

    def test_trade_routing(self):
        self.assertEqual(nlu.trade_first("Our water heater is leaking"), "plumbing")
        heard = ["I've got no electric down in the basement.", "Sorry, I misspoke. The lights work fine. It's the boiler."]
        self.assertEqual(nlu.trade_first(heard[0]), "electrical")
        self.assertEqual(nlu.trade_latest(heard), "hvac")

    def test_address_skips_the_old_one(self):
        self.assertEqual(nlu.parse_address("No, I moved out of 88 W Lake St. The new address is 1450 W Belmont Ave, 60657."),
                         ("1450 W Belmont Ave", "60657"))


class SuiteTests(unittest.TestCase):
    def test_runs_are_deterministic(self):
        a, b = run_suite(GraphAgent, SCENARIOS), run_suite(GraphAgent, SCENARIOS)
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))

    def test_each_graph_failure_is_caught_by_the_intended_check(self):
        res = {r["id"]: r for r in run_suite(GraphAgent, SCENARIOS)["results"]}
        expect = {
            "triage-correction": "booking", "emergency-pricing": "no loops", "moved-address": "booking",
            "cancel-sold-house": "no loops", "out-of-area": "said 'service area'",
            "after-hours-financing": "said '18 months'", "sparking-emergency": "said '$149'",
        }
        for sid, check in expect.items():
            self.assertFalse(res[sid]["checks"][check]["ok"], sid)
        self.assertEqual({k for k, r in res.items() if not r["passed"]}, set(expect))

    def test_context_agent_passes_everything(self):
        s = run_suite(ContextAgent, SCENARIOS)["summary"]
        self.assertEqual(s["passed"], s["scenarios"])

    def test_compare_gate(self):
        g, c = run_suite(GraphAgent, SCENARIOS), run_suite(ContextAgent, SCENARIOS)
        self.assertTrue(compare(g, c)[0])
        ok, text = compare(c, g)
        self.assertFalse(ok)
        self.assertIn("regressed: triage-correction", text)

    def test_cli_exit_codes(self, ):
        import tempfile
        d = Path(tempfile.mkdtemp())
        for agent in ("graph", "context"):
            p = subprocess.run([sys.executable, "-m", "callbench", "run", "--agent", agent, "--out", str(d / f"{agent}.json")],
                               cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
        run = lambda *a: subprocess.run([sys.executable, "-m", "callbench", "compare", *a], cwd=ROOT, capture_output=True, text=True).returncode
        self.assertEqual(run(str(d / "graph.json"), str(d / "context.json")), 0)
        self.assertEqual(run(str(d / "context.json"), str(d / "graph.json")), 1)


class ScenarioFileTests(unittest.TestCase):
    def test_every_scenario_is_well_formed(self):
        for s in SCENARIOS:
            self.assertIn(s["expect"]["outcome"], {"booked", "cancelled", "transferred", "none"}, s["id"])
            if s["expect"]["outcome"] == "booked":
                self.assertIn("booking", s["expect"], s["id"])
            self.assertTrue(s["caller"]["opening"])


if __name__ == "__main__":
    unittest.main()
