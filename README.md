# Septa

**From-scratch agent loop in pure Python.** A conversational AI assistant for
OSS maintainers that classifies GitHub issues and searches documentation.
No LangChain, no LangGraph — just a `while not done` loop you can read in
one sitting.

Built as Week 14 of my AI/ML engineering transition. This is `v0` — the
pedagogical version, where every line is mine. Later weeks add LangGraph
(Week 18), observability (Week 16), and production deployment (Month 4+).

---

## What it does

Septa is an agent that uses two tools:

| Tool | Does | Service |
|---|---|---|
| `classify_issue` | Predicts whether a GitHub issue will be resolved within 7 days | [github-issue-triage](https://github.com/pugal-mugilan/github-issue-triage) |
| `search_docs` | Hybrid retrieval (BM25 + dense + reranker) over indexed Q&A | [hybrid-rag-retriever](https://github.com/pugal-mugilan/hybrid-rag-retriever) |

Claude (claude-sonnet-4-6) is the reasoning engine. Septa itself is the glue:
system prompt + tool schemas + the loop.

---

## Architecture

```
┌──────────────────────────────────────────────┐
│  septa (CLI)                                 │
│    agent.py — while not done loop            │
│    tools.py — tool schemas + HTTP clients    │
└─────────┬────────────────────────────────┬───┘
          │                                │
          │ HTTP POST                      │ HTTP POST
          ▼                                ▼
  ┌───────────────────┐         ┌──────────────────────┐
  │ github-issue-     │         │ hybrid-rag-          │
  │ triage            │         │ retriever            │
  │ FastAPI :8000     │         │ FastAPI :8001        │
  │                   │         │  + Qdrant :6333      │
  └───────────────────┘         └──────────────────────┘
```

Three services, three repos, communicating over HTTP. Same pattern real
production uses. Future `support-platform` repo will add a `docker-compose.yml`
to run all three with one command.

---

## The agent loop (the whole idea in 20 lines)

```python
for iteration in range(MAX_ITERATIONS):
    response = client.messages.create(
        model=MODEL,
        system=SYSTEM_PROMPT,
        tools=TOOL_SCHEMAS,
        messages=messages,
    )
    messages.append({"role": "assistant", "content": response.content})

    if response.stop_reason != "tool_use":
        return messages

    tool_results = []
    for block in response.content:
        if block.type == "tool_use":
            result = TOOLS[block.name](**block.input)
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": json.dumps(result),
            })
    messages.append({"role": "user", "content": tool_results})
```

Three jobs per iteration: call the LLM, check if it called a tool, dispatch
the tool and append the result. Loop until the LLM stops calling tools.
That's the whole thing.

---

## Running it

### Prerequisites
- Python 3.12 (I use [uv](https://docs.astral.sh/uv/) to manage versions)
- Docker (for Qdrant, used by the retriever)
- An Anthropic API key with credits

### Setup

```bash
git clone https://github.com/pugal-mugilan/septa
cd septa

uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt

cp .env.example .env
# then edit .env — paste your ANTHROPIC_API_KEY
```

### Start the two dependency services

In separate terminals, clone and start:

```bash
# Terminal 1 — the classifier
cd ../github-issue-triage
# follow its README setup
uvicorn app.main:app --port 8000

# Terminal 2 — Qdrant + the retriever
cd ../hybrid-rag-retriever
docker compose up -d
uvicorn app.main:app --port 8001
```

### Run septa

```bash
cd ../septa
python agent.py
```

Chat with it until `quit` or Ctrl+D. Conversations are saved to `conversations/`
as timestamped JSON files for debugging.

---

## What's in this repo

```
septa/
├── agent.py          # the while-not-done loop + CLI
├── tools.py          # tool functions + JSON schemas + dispatcher
├── config.py         # env vars and constants
├── conversations/    # JSON logs (gitignored)
├── FAILURES.md       # known failure modes + how septa handles them
├── BACKLOG.md        # features deferred to later weeks
├── README.md         # this file
├── requirements.txt
└── .env.example
```

Three Python files, about 530 lines including comments. Readable in one sitting.

---

## Known limitations (v0)

- **Single-user CLI only.** No web UI, no multi-user. See `BACKLOG.md`.
- **Retriever queries take ~22s.** Upstream BM25 bottleneck — see
  `BACKLOG.md` for the Week 15/16 fix.
- **No token budget per session.** Trust `MAX_ITERATIONS` for now.
- **Sequential tool calls.** Parallel calls land in Week 18.

---

## License

MIT