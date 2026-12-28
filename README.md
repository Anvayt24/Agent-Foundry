# AgentFoundry

**Describe your agent once, see it run in four architectures, and find out which one is worth building.**

You are about to build an agent. Should it be one agent, or a team with a planner and a verifier? AgentFoundry answers that with a test instead of a guess. You describe the agent in a folder: its tools, its rules, and some jobs with a way to check them. AgentFoundry runs it as a single agent, a worker with a verifier, a planned pipeline, and a group of peers that message each other. Then it shows which one did the most jobs right, and what each one cost in tokens and time.

![Report comparing four architectures, with a timeline of agents passing work to each other](docs/report.png)

*Part of a real report: 48 runs of a 2B model on a laptop. The bars compare the four architectures. The timeline shows three workers running at once.*

It works for agents that are given a job, do it with their tools, and stop. The subject does not matter: fixing code, using a browser and processing refunds are all just folders of tools, rules, jobs and checks. It does not yet cover agents that chat back and forth with a user, speak, or need to see images. See [Limits](#limits).

## Try it

Needs Python 3.11 or newer.

```bash
git clone https://github.com/Anvayt24/Agent-Foundry.git
cd Agent-Foundry
pip install -e .
foundry demo
```

`demo` replays a recorded comparison of a real model, so it needs no key and no network. In the report, pick any result to see its timeline.

> Install from this repository, not from PyPI. The `agentfoundry` package there is an unrelated project.

To run your own, copy `.env.example` to `.env` and set one thing:

| You have | Set |
|---|---|
| A Gemini key | `GEMINI_API_KEY` |
| An OpenAI key | `OPENAI_API_KEY` |
| Ollama on this machine | nothing, or `LLM_MODEL` to choose a model |
| llama.cpp, LM Studio, Groq, OpenRouter and similar | `LLM_BASE_URL` and `LLM_MODEL` |

## Describe your agent

Copy the example closest to yours from [examples/](examples) and change it:

```text
refund-agent/
  tasks.toml     the jobs, and how to check each one (the only file you must have)
  agent.toml     the agent's rules and limits
  tools.py       your own tools, as Python functions
  mcp.json       tools from any MCP server: browsers, databases, GitHub, email
  files/         what every run starts from
  knowledge/     documents the agent can search
  checks/        scripts that decide pass or fail
```

Then three commands:

```bash
foundry doctor refund-agent                      # do the tools start, and do the checks make sense?
foundry try refund-agent --task too-old -t a2a   # watch one job in one architecture, step by step
foundry bench refund-agent -n 3                  # run every job in all four, three times, and compare
```

### Tools

A function in `tools.py` is a tool. The model sees its name, type hints and docstring:

```python
def refund_order(order_id: int) -> str:
    """Refund one order in full. This cannot be undone."""
```

For ready-made tools, add an `mcp.json` in the usual format. `${workspace}`, `${agent}` and `${ANY_VARIABLE}` are filled in, so keys stay out of the file:

```json
{ "mcpServers": { "browser": { "command": "npx", "args": ["-y", "@playwright/mcp@0.0.88", "--headless", "--isolated"] } } }
```

### Rules and limits

Everything in `agent.toml` is optional:

| Setting | What it does |
|---|---|
| `instructions` | The agent's rules. Every role in every architecture gets them |
| `builtin_tools` | `false` removes the bundled file and memory tools |
| `use_tools` | Offers only the tools you name. Fewer tools means fewer tokens and mistakes |
| `per_worker` | Servers that workers cannot share, such as a browser. Each worker gets its own |
| `setup` | A command run before every run, such as one that builds a fresh database |
| `env` | Variables that `tools.py` and your scripts may see |
| `max_steps`, `max_tool_result`, `tool_timeout` | Limits for one agent |

### Jobs and checks

```toml
[[task]]
id = "too-old"
kind = "refuse"                       # a label for the report
prompt = "Refund order 104."
any_of = ["45", "too old"]            # the answer must say one of these
check = "python checks/refunds.py"    # and this must exit with 0
```

`check` is any command in any language. It runs after the agent has finished, in the files the agent leaves behind, so it can look at what really happened instead of what the agent says happened. Exit code 0 is a pass. Otherwise its last line of output is shown as the reason. It can also read the answer and every tool call, as JSON on standard input.

For simple jobs, matching text is enough: `contains`, `any_of` and `excludes` for the answer, and `file`, `file_contains` and `file_excludes` for a saved file. No model grades another model.

**Every run starts from a fresh copy** of `files/`, so one run cannot affect the next. Keep your agent's data there, or rebuild it in `setup`. If your tools reach something outside that folder, such as a real mailbox, point them at a test copy: a bench repeats every job many times.

> An agent folder runs code on your computer: its tools, setup and checks, and whatever a coding agent writes. There is no sandbox. Only run folders you trust.

### Three examples

| Example | Tools | How it is checked |
|---|---|---|
| [orders](examples/orders) | Three Python functions on a database | Which orders were really refunded |
| [coder](examples/coder) | The bundled file tools, and one that runs Python | Hidden tests on the code it wrote |
| [browser](examples/browser) | A real Chrome through Playwright, on a small test shop | What is really in the cart. Needs Node.js and Chrome |

## Read the result

The advice at the top of the report is careful on purpose. It picks the cheapest architecture that the best one does not measurably beat, and it says so when there are too few runs to tell. Aim for 10 to 20 jobs, and use the model your real agent will use.

If a bench is interrupted, run the same command again and it continues. That includes free API tiers: it waits when a provider asks it to slow down, tries again when a call gets no answer, and stops without counting a failure when the daily quota is used up. If you change the agent, the model or an architecture, it starts again and keeps the old results in a separate folder.

`foundry probe` tests the verifier on its own. It takes a right answer, changes one value, and checks that the verifier notices.

## What it found

### The refund agent, on two models

The [orders](examples/orders) example gives refunds under three rules. Its 8 jobs were run once per architecture, on Gemini 3.5 Flash-Lite and on Qwen3.5 2B, a very small model on a laptop.

| | Gemini: passed | Tokens per job | Wrong refunds | Qwen: passed | Tokens per job | Wrong refunds |
|---|---|---|---|---|---|---|
| `single` | 6 of 8 | 1,553 | 1 | 3 of 8 | 5,112 | 3 |
| `checked` | 6 of 8 | 2,077 | 1 | 2 of 8 | 17,550 | 10 |
| `pipeline` | 6 of 8 | 2,277 | 1 | 4 of 8 | 31,995 | 79 |
| `a2a` | 6 of 8 | 2,295 | 1 | 4 of 8 | 32,125 | 79 |

**The fix was a better tool, not more agents.** On Gemini, all four architectures failed the same two jobs for the same reason: the model miscounted the days since delivery. The verifier made the same mistake and approved it every time. We then changed one line in the tool, so that it also says how many days ago an order arrived. The single agent went from 6 of 8 to 8 of 8, with fewer tokens than before.

**On the small model, a team made things worse.** Asked for one refund, the single agent made it and stopped. In the other three, the verifier rejected that correct refund, and the worker refunded the same order five times. On a larger job the planned teams refunded all seven orders ten or eleven times each. Those teams passed one more job than the single agent, so the pass rate alone would not have shown the damage. Open the runs that failed as well.

### Other agents

| Agent | Model | Result |
|---|---|---|
| Coding, [coder](examples/coder) | Gemini 3.5 Flash-Lite | All four passed the same 5 of 5 jobs, at 10,096 to 12,812 tokens per job, so nothing here calls for a team. The free daily quota ran out before the other 2 jobs were finished by all four |
| Browser, [browser](examples/browser) | Gemini 3.1 Flash-Lite | A trial, not a comparison: all four drove a real Chrome, and the 7 runs made, over 2 of the 6 jobs, all passed |
| Looking things up, the 12 starter jobs | Qwen3.5 2B | `single` and `checked` 9 of 12, `pipeline` and `a2a` 8 of 12. The teams used 1.7 to 1.9 times the tokens |

In the starter runs you can see how a team loses an answer that one agent gets right. In `incident-lead` the verifier talked the worker out of the right name. In `queue-on-call` the last subtask was "find who is on call for the identified team", and the worker answered with the team's name. `foundry demo` replays three of these jobs, and the rest by name, for example `foundry demo --task queue-on-call`.

Read all of this as an example, not a ranking. There are few jobs, each was run once, and some prompts were improved while watching these models attempt some of the same jobs. That is the reason to run it on your own.

## Why

"Add a planner and a verifier" is easy advice to give and expensive to follow. Published results say it depends on the task:

- [Towards a Science of Scaling Agent Systems](https://arxiv.org/abs/2512.08296) tested 260 configurations. A central coordinator improved a financial task that splits into parts by 80.8%. On step-by-step planning, every multi-agent design made results worse, by 39% to 70%.
- [Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/abs/2503.13657) lists 14 ways these systems break, and one of its three groups is verification: checks that are missing, incomplete or wrong.

Those are averages over other people's tasks. This tool gives you the answer for yours.

## The four architectures

The commands and code call these topologies.

| Name | What happens | What it adds |
|---|---|---|
| `single` | One worker does everything | The baseline |
| `checked` | A verifier can send the work back | Checking |
| `pipeline` | A planner splits the task. Each part is done and checked in order | Planning |
| `a2a` | The same roles as peers with inboxes. Independent parts run at the same time | Parallel work, no central loop |

Each row adds one idea to the row above, so the difference between two rows is the value of that idea. All four use the same role code, in [roles.py](src/agentfoundry/roles.py). Only [topologies.py](src/agentfoundry/topologies.py) differs, and it is short enough to read in one sitting.

```mermaid
flowchart LR
  U([request]) --> P[planner]
  P -- task --> W1[worker-1]
  P -- task --> W2[worker-2]
  W1 -- result --> V[verifier]
  W2 -- result --> V
  V -- "revise (straight back to the same worker)" --> W1
  V -- verified --> P
  P --> A([answer])
```

## Add your own architecture

An architecture is one function in [topologies.py](src/agentfoundry/topologies.py). It decides who works, in what order, and who checks. The `kit` gives it the roles: `plan`, `work`, `verify` and `write`. This one plans but never checks:

```python
async def planned(request: str, kit: Kit) -> Outcome:
    done: dict[str, Result] = {}
    for subtask in await kit.plan(request):
        done[subtask.id] = await kit.work(subtask, done)
    results = list(done.values())
    return Outcome(await kit.write(request, results), results)
```

Add `"planned": planned` to the `TOPOLOGIES` dictionary in the same file, then compare it:

```bash
foundry bench refund-agent -t single,pipeline,planned
```

## Where this is useful

- **To choose an architecture** before you build, or to find out whether the verifier you already have pays for itself.
- **To test a new architecture** against the four that are built in.
- **After you change something.** Swap the model or a rule, run the bench again, and compare.
- **To learn or teach.** The timeline shows every model call, tool call and message, and the code has no framework between you and the loop.

It compares designs. It is not a framework for building the final product. For that, look at LangGraph, CrewAI or Microsoft Agent Framework.

## How it works

| File | Job |
|---|---|
| [suite.py](src/agentfoundry/suite.py) | The agent folder: loading it, fresh files, setup and checks |
| [tools.py](src/agentfoundry/tools.py), [python_tools.py](src/agentfoundry/python_tools.py) | Your tools, from `mcp.json` and `tools.py` |
| [agent.py](src/agentfoundry/agent.py) | One agent: call the model, run the tools it asks for, repeat |
| [roles.py](src/agentfoundry/roles.py) | Planner, worker and verifier, with their prompts |
| [topologies.py](src/agentfoundry/topologies.py), [messaging.py](src/agentfoundry/messaging.py) | The four architectures, and the inboxes that peers use |
| [bench.py](src/agentfoundry/bench.py) | Running everything, and the statistics |
| [trace.py](src/agentfoundry/trace.py), [report.py](src/agentfoundry/report.py) | The event log and the HTML page |
| [mcp_server.py](src/agentfoundry/mcp_server.py), [store.py](src/agentfoundry/store.py) | The bundled file tools, knowledge search and memory |
| [a2a_server.py](src/agentfoundry/a2a_server.py) | The A2A network protocol |

**The verifier works from evidence.** It gets the job, your rules, the worker's answer, and what the worker's tools really returned. If it rejects the answer, the worker gets the reason and a list of what it already did, and tries again.

**No tool sees your model's API key**, unless you name it in `env` or `mcp.json`.

**"A2A" means two things here.** The `a2a` architecture is agents passing messages inside one program. Separately, `foundry serve` lets other programs send jobs about a folder of files over the [A2A protocol](https://a2a-protocol.org/latest/specification/), v1.0:

```bash
pip install -e ".[a2a]"
foundry ingest ./docs             # optional: documents it can search
foundry serve -w ./my-project     # card at http://127.0.0.1:9999/.well-known/agent-card.json
```

The server has no login, and a caller can ask it to write files in that folder. Keep it on your own machine or put it behind something that checks who is calling.

## Limits

- It fits agents that take a job, do it and stop. It does not yet simulate a user for agents that hold a conversation, and it does not suit live voice or agents that run for days.
- It tests the design with its own general-purpose agents, not your finished code. The closer your tools and jobs are to the real thing, the more the result means.
- A check needs a clear pass or fail. Style and taste are out of reach.
- Tools can return text only. Images such as screenshots are not passed to the model.
- A model that runs one request at a time, like most local setups, gains little speed from `a2a`.
- So far it has been run on Windows, with Gemini and with a local model. The OpenAI and embedding settings follow the providers' documentation but have not been run against the live services. `foundry doctor` will tell you if yours works.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

The tests use a fake model, so they need no key. They do start the real MCP server, and they talk to the A2A server with the official client.
