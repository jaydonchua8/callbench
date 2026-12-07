"""Runs the LLM adapters against local stand-in servers that replay a scripted model."""
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from callbench.agents import AnthropicAgent, OpenAIAgent
from callbench.runner import load_scenarios, run_call

SC = {s["id"]: s for s in load_scenarios(Path(__file__).resolve().parent.parent / "scenarios")}["hvac-standard"]
BOOK_ARGS = {"phone": "3125550101", "address": "2210 N Clark St", "zip": "60614", "trade": "hvac",
             "slot": "2027-01-12T10:00", "summary": "furnace banging"}
# What the "model" does on each request: a tool call or a line to say.
SCRIPT = [
    ("tool", "lookup_customer", {"phone": "3125550101"}),
    ("text", "Is this for your home at 2210 N Clark St?"),
    ("text", "What day and time work for you?"),
    ("text", "To confirm, hvac service at 2210 N Clark St tomorrow at 10am. Shall I book it?"),
    ("tool", "book_job", BOOK_ARGS),
    ("text", "You're booked. Have a great day."),
]


def serve(kind):
    log = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            log.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body})
            step = SCRIPT[len(log) - 1]
            if kind == "anthropic":
                content = ([{"type": "tool_use", "id": f"tu{len(log)}", "name": step[1], "input": step[2]}]
                           if step[0] == "tool" else [{"type": "text", "text": step[1]}])
                out = {"content": content, "stop_reason": "tool_use" if step[0] == "tool" else "end_turn"}
            else:
                msg = ({"role": "assistant", "content": None, "tool_calls": [{"id": f"c{len(log)}", "type": "function",
                        "function": {"name": step[1], "arguments": json.dumps(step[2])}}]}
                       if step[0] == "tool" else {"role": "assistant", "content": step[1]})
                out = {"choices": [{"message": msg}]}
            data = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, log


class AdapterTests(unittest.TestCase):
    def test_anthropic_adapter_runs_a_full_call(self):
        srv, log = serve("anthropic")
        try:
            agent = AnthropicAgent(model="test-model", base_url=f"http://127.0.0.1:{srv.server_port}", api_key="k1")
            r = run_call(agent, SC)
        finally:
            srv.shutdown()
        self.assertTrue(r["passed"], r["checks"])
        self.assertEqual(len(log), len(SCRIPT))
        first = log[0]
        self.assertEqual(first["path"], "/v1/messages")
        self.assertEqual(first["headers"]["x-api-key"], "k1")
        self.assertEqual(first["headers"]["anthropic-version"], "2023-06-01")
        self.assertEqual(first["body"]["model"], "test-model")
        self.assertIn("2210", json.dumps(log[1]["body"]["messages"][-1]), "tool result is sent back to the model")
        self.assertEqual(log[1]["body"]["messages"][-1]["content"][0]["tool_use_id"], "tu1")
        self.assertIn("Monday", first["body"]["system"])
        self.assertEqual({t["name"] for t in first["body"]["tools"]},
                         {"lookup_customer", "get_pricing", "check_availability", "book_job", "cancel_job", "transfer_to_human"})

    def test_openai_compatible_adapter_runs_a_full_call(self):
        srv, log = serve("openai")
        try:
            agent = OpenAIAgent(model="open-weights", base_url=f"http://127.0.0.1:{srv.server_port}/v1", api_key="k2")
            r = run_call(agent, SC)
        finally:
            srv.shutdown()
        self.assertTrue(r["passed"], r["checks"])
        self.assertEqual(log[0]["path"], "/v1/chat/completions")
        self.assertEqual(log[0]["headers"]["authorization"], "Bearer k2")
        self.assertEqual(log[0]["body"]["messages"][0]["role"], "system")
        tool_msg = log[1]["body"]["messages"][-1]
        self.assertEqual((tool_msg["role"], tool_msg["tool_call_id"]), ("tool", "c1"))
        self.assertEqual(r["bookings"][0]["slot"], "2027-01-12T10:00")

    def test_tool_errors_are_returned_to_the_model_not_raised(self):
        agent = AnthropicAgent(api_key="x")
        from callbench.world import World
        agent.start(World.from_scenario(SC), "3125550101")
        self.assertIn("error", json.loads(agent._run_tool("cancel_job", {"job_id": "nope"})))


if __name__ == "__main__":
    unittest.main()
