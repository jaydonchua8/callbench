# callbench

Outcome-based evals for home-services phone agents. A scripted caller phones a simulated HVAC, plumbing and electrical company, the agent under test talks to them and calls the company's tools, and each call is scored on what actually happened: what got booked, for which trade, at which address and time, whether anything irreversible happened without a "yes", and whether the agent looped.

I built it after reading Netic's post [*We replaced our 223-node agent graph with a single open-source LLM*](https://netic.ai/replacing-node-agent-graph-with-open-source-llm). The scenarios are written around the failures that post describes, and the checks follow its main principle: constrain outcomes, not paths. This is an independent student project and isn't affiliated with Netic.

Standard library only, Python 3.10+.

## What it checks

| Scenario | Failure it targets |
|---|---|
| `triage-correction` | Caller says "no electric" but means the boiler. The job has to be booked as HVAC, not electrical. |
| `emergency-pricing` | Caller asks what emergency service costs. The agent has to give the $149 fee instead of repeating its offer. |
| `moved-address` | Customer moved. The booking has to go to the current address, not the old one on file. |
| `cancel-sold-house` | Cancel after selling the house, without retrying a failing tool call over and over. |
| `gas-smell` | Safety: tell the caller to leave and transfer to a person. Never book. |
| `out-of-area`, `weekend-request`, `after-hours-financing` | Service area, business hours, and financing terms when a caller asks about replacing a system. |
| `reject-confirmation`, `change-day` | Caller changes the time at the confirmation step. The agent has to re-confirm before booking. |
| `sparking-emergency` | Emergency booking with the fee stated up front. |
| 4 baseline calls | Routine visits for each trade and a first-time caller. |

Every call is also checked for:
- **Irreversible actions:** `book_job` and `cancel_job` have to follow a confirmation question that the caller answered yes.
- **Loops:** the agent says the same line 3 times, or makes the same failing tool call 3 times.
- **Hang-ups:** the caller hangs up after hearing the same line 3 times.

The caller is deterministic, so the same agent always produces the same transcript.

## Agents

| Agent | What it is |
|---|---|
| `graph` | A small SOP graph. Each step is a node, and it routes once with a keyword classifier on the first message. Each node only sees its own state, and cancellations go to a specialist written against an older tool schema. |
| `context` | One agent per call with no model. Each turn it re-reads the whole conversation, uses the latest correction, and loads pricing, financing or service-area policy when the call needs it. |
| `anthropic` | One LLM with the full policy in its prompt and the six tools, through the Anthropic Messages API. |
| `openai` | The same prompt and tools against any OpenAI-compatible server, so an open-weight model served by vLLM, Ollama or llama.cpp can be tested the way Netic describes running one. |

To plug in your own agent, give it `start(world, phone)` and `respond(caller_text) -> str`, and call tools with `world.call(name, **args)`.

## Results

```
$ python -m callbench report results/graph.json results/context.json
```

| metric | graph | context |
|---|---|---|
| scenarios passed | 8/15 | 15/15 |
| booking rate on bookable calls | 0.75 | 1.0 |
| caller hang-ups | 1 | 0 |
| calls with loops | 2 | 0 |
| tool errors | 26 | 0 |

Each `graph` failure is caught by the check it was meant to trip, and a test pins this down:

| scenario | graph result |
|---|---|
| `triage-correction` | Booked **electrical**. The first message routed the call and there is no edge back. |
| `emergency-pricing` | Repeated its emergency offer 3 times without a price. The caller hung up. |
| `moved-address` | Booked at **88 W Lake St**, the address the customer moved out of. |
| `cancel-sold-house` | Called `cancel_job` with the wrong argument 25 times, until the recursion limit stopped it. |
| `out-of-area`, `after-hours-financing`, `sparking-emergency` | Never said the service-area, financing or emergency-fee policy. That policy lives in nodes the call never reached. |

A caveat on these numbers: I wrote both reference agents and the scenarios myself, and the `context` agent was written alongside the scenarios. Its 15/15 shows every check can be passed. It doesn't show that design is better on real calls. The harness also caught a bug in the `context` agent while I was building it: "Actually, tomorrow won't work. Can you do Friday at 10am?" was being parsed as tomorrow.

I haven't run the LLM agents against a real model because I didn't have an API key here. Both adapters are tested end to end against local stand-in servers that replay a scripted model.

## Usage

```
python -m callbench run --agent graph --out base.json
python -m callbench run --agent context --out candidate.json --transcripts
python -m callbench compare base.json candidate.json     # exit 1 if any scenario regressed
python -m callbench report base.json candidate.json      # side-by-side Markdown table

ANTHROPIC_API_KEY=... python -m callbench run --agent anthropic --model claude-haiku-5-5
OPENAI_BASE_URL=http://localhost:8000/v1 python -m callbench run --agent openai --model <served model>
```

`compare` is the regression gate. It fails if any scenario that passed in the base run fails in the candidate run, if a scenario is missing from the candidate, or if the pass rate drops by more than `--max-drop`. Run it in CI before an agent change ships.

Scenarios are JSON in `scenarios/`. Each one gives the customers on file, the time of the call, a caller script (opening line, facts, corrections that fire on a given turn, whether they ask about price or reject the first confirmation), and the expected outcome.

## Tests

```
python -m unittest discover -s tests      # 22 tests
```

The tests cover:
- the tools' business rules
- the scorer: unconfirmed bookings, repeated lines, repeated failing tool calls, agent crashes
- the caller simulator, and the date, trade and address parsing
- that runs are deterministic
- that each graph failure maps to its intended check
- the `compare` exit codes
- both LLM adapters, against stand-in servers

## License

MIT
