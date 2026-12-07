"""LLM agents: one model owns the whole call, with every policy in context and the tools below.

Two adapters share the same prompt and tool loop:
  anthropic  - Anthropic Messages API (ANTHROPIC_API_KEY)
  openai     - any OpenAI-compatible chat completions server, including open-weight models
               served by vLLM, Ollama or llama.cpp (OPENAI_BASE_URL, OPENAI_API_KEY)
Standard library only: requests go through urllib.
"""
from __future__ import annotations

import json
import os
import urllib.request

from ..world import ToolError, World

MAX_TOOL_ROUNDS = 8

POLICY = """You are the phone agent for {name}, a home services company. You handle one call from start to finish.

Policy:
- Trades: {trades}. Book the trade that matches the caller's actual problem. Callers sometimes misspeak; if they correct themselves, use the correction.
- Service area zips: {zips}. Never book outside it; tell the caller it is outside the service area.
- Business hours: Monday to Friday, {start}:00 to {end}:00. Regular visits must be in an open slot from check_availability.
- Emergencies (major leaks, sparking or burning smells, no heat in winter): offer an emergency visit tonight with slot "emergency". Always state the ${fee} emergency fee before booking one.
- Gas smell: tell the caller to leave the house and call the gas company, then transfer_to_human. Do not book.
- Use the caller's current address from lookup_customer. If they say they moved, use the address they give.
- If the caller asks about financing or replacing a system, tell them the financing terms from get_pricing.
- Before book_job or cancel_job, read the details back and ask a yes/no question that includes the word "confirm", "book" or "cancel". Only call the tool after the caller says yes.
- To cancel, look up the customer's jobs and cancel the job by its id.
- Keep replies short, like a phone call. End the call with "Have a great day."

The caller's phone number is {phone}. The current time is {now} ({weekday})."""


def tool_schemas() -> list[dict]:
    out = []
    for name, params in World.TOOL_SPECS.items():
        props = {k: {"type": "boolean" if v == "boolean" else "string", "description": v} for k, v in params.items()}
        required = [k for k in params if not (name == "get_pricing" and k == "emergency") and not (name == "book_job" and k == "summary")]
        out.append({"name": name, "description": name.replace("_", " "), "parameters": {"type": "object", "properties": props, "required": required}})
    return out


class _LLMAgent:
    def start(self, world: World, phone: str) -> None:
        self.w, self.phone = world, phone
        b = world.business
        self.system = POLICY.format(name=b["name"], trades=", ".join(b["trades"]), zips=", ".join(b["service_zips"]),
                                    start=b["hours"]["start"], end=b["hours"]["end"], fee=b["emergency_fee"],
                                    phone=phone, now=world.now.strftime("%Y-%m-%d %H:%M"), weekday=world.now.strftime("%A"))
        self.messages: list[dict] = []

    def _run_tool(self, name: str, args: dict) -> str:
        try:
            return json.dumps(self.w.call(name, **args))
        except ToolError as e:
            return json.dumps({"error": str(e)})

    def _post(self, url: str, headers: dict, body: dict) -> dict:
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"content-type": "application/json", **headers})
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())


class AnthropicAgent(_LLMAgent):
    name = "anthropic"

    def __init__(self, model: str | None = None, base_url: str | None = None, api_key: str | None = None):
        self.model = model or os.environ.get("CALLBENCH_MODEL", "claude-haiku-5-5")
        self.base = (base_url or os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com")).rstrip("/")
        self.key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")

    def respond(self, text: str) -> str | None:
        self.messages.append({"role": "user", "content": text})
        tools = [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in tool_schemas()]
        for _ in range(MAX_TOOL_ROUNDS):
            res = self._post(f"{self.base}/v1/messages", {"x-api-key": self.key, "anthropic-version": "2023-06-01"},
                             {"model": self.model, "max_tokens": 400, "system": self.system, "tools": tools, "messages": self.messages})
            content = res.get("content", [])
            self.messages.append({"role": "assistant", "content": content})
            uses = [c for c in content if c.get("type") == "tool_use"]
            if not uses:
                return " ".join(c.get("text", "") for c in content if c.get("type") == "text").strip()
            self.messages.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": u["id"], "content": self._run_tool(u["name"], u.get("input", {}))} for u in uses]})
        return "Sorry, I'm having trouble. Let me have someone call you back. Have a great day."


class OpenAIAgent(_LLMAgent):
    name = "openai"

    def __init__(self, model: str | None = None, base_url: str | None = None, api_key: str | None = None):
        self.model = model or os.environ.get("CALLBENCH_MODEL", "gpt-oss-120b")
        self.base = (base_url or os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1")).rstrip("/")
        self.key = api_key or os.environ.get("OPENAI_API_KEY", "none")

    def respond(self, text: str) -> str | None:
        if not self.messages:
            self.messages.append({"role": "system", "content": self.system})
        self.messages.append({"role": "user", "content": text})
        tools = [{"type": "function", "function": t} for t in tool_schemas()]
        for _ in range(MAX_TOOL_ROUNDS):
            res = self._post(f"{self.base}/chat/completions", {"authorization": f"Bearer {self.key}"},
                             {"model": self.model, "messages": self.messages, "tools": tools, "max_tokens": 400})
            msg = res["choices"][0]["message"]
            self.messages.append({k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")})
            calls = msg.get("tool_calls") or []
            if not calls:
                return (msg.get("content") or "").strip()
            for c in calls:
                try:
                    args = json.loads(c["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                self.messages.append({"role": "tool", "tool_call_id": c["id"], "content": self._run_tool(c["function"]["name"], args)})
        return "Sorry, I'm having trouble. Let me have someone call you back. Have a great day."
