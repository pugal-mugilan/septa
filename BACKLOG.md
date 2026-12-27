# Septa: Deferred Features

Left out of v0 (Week 14) on purpose, to keep the scope small.

## Week 15/16: Retriever speed
- **Problem:** `search_docs` takes ~22s. BM25 scores all ~648K chunks in pure Python.
- **Options:** inverted index, a faster BM25 library, or Qdrant sparse vectors.
- **After the fix:** lower `RETRIEVER_TIMEOUT` from 60s back to 15s.

## Week 16: Cost and observability
- **Token tracking:** sum `response.usage` across the loop.
- **Session budget:** stop when a session passes a token limit.
- **Langfuse tracing:** cost, latency and tokens for every LLM and tool call.

## Week 18: LangGraph rewrite (v1)
- **LangGraph state machine:** replaces the hand-written loop.
- **Parallel tool calls:** run multiple tool calls at once. Low value with 2 tools.
- **Context overflow:** trim or summarize old messages.

## Month 4+: Product features
- **Streaming:** show the answer as it is generated. Needs a UI first.
- **Retries:** for temporary network failures, once services leave localhost.
- **Web UI and multi-user storage:** v0 is a single-user CLI.
