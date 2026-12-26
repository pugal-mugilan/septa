# Septa — Failure Modes

The five failure modes from the Week 14 plan, tested against septa v0,
with how septa handles each.

---

## 1. Tool call infinite loops

**Scenario:** The LLM keeps calling the same tool with the same arguments,
never deciding it has enough info to answer.

**How septa handles it:** Hard cap at `MAX_ITERATIONS = 10` in `config.py`.
The `for iteration in range(MAX_ITERATIONS)` loop in `run_agent()` is
bounded — if we fall out, we append a synthetic message telling the user
the agent stopped, and return control.

**Observed in testing:** Not triggered during manual tests. Would need
a deliberately confusing prompt to force. The cap is the safety net,
not a frequent event.

**Real fix (deferred):** Cost-aware stopping — cut off before 10 iterations
if cumulative token spend crosses a budget. Week 16 with Langfuse.

---

## 2. Structured output parsing failures

**Scenario:** The LLM returns malformed JSON in a tool call (e.g. a
truncated argument block), and the dispatcher crashes trying to use it.

**How septa handles it:** Two layers.
1. The Anthropic SDK parses the tool_use block before we see it. If
   the model emits invalid structure, the SDK raises before our code runs.
2. If dispatch itself crashes (bad argument types), we catch with
   `try/except Exception` in `run_agent()` and return
   `{"error": "tool crashed: ..."}` to the LLM.

**Observed in testing:** Not triggered. Claude Sonnet 4.6 reliably emits
valid tool calls. Would be more common with smaller models.

**Real fix (deferred):** Pydantic validation of tool inputs before dispatch.
Would give clearer error messages back to the LLM. Low priority.

---

## 3. Context overflow

**Scenario:** Long conversations grow the `messages` list past the model's
context window, causing a 400 error.

**How septa handles it:** Doesn't, right now. `MAX_TOKENS = 1024` caps
each individual response, but conversation history grows unbounded.

**Observed in testing:** Not hit in a 3-message session. Would happen after
~20-30 turns with heavy tool results, or fewer turns if retriever returns
large chunks.

**Real fix (deferred):**
- Simple: truncate oldest messages when history exceeds a token threshold.
- Better: summarize older turns into a single "context" message.
- Best: use Anthropic's prompt caching to make long histories cheap.
All three land Week 15/16.

---

## 4. Hallucinated tool names

**Scenario:** The LLM emits a `tool_use` block with a tool name that
doesn't exist in `TOOLS` (e.g. `"web_search"` when we only have two tools).

**How septa handles it:** Explicit check in the dispatcher:
```python
if tool_name not in TOOLS:
    result = {"error": f"unknown tool: {tool_name}"}
```
The error goes back to the LLM as a tool result; the LLM then either
tries a different tool or tells the user it can't help.

**Observed in testing:** Not triggered. The system prompt lists tools
explicitly, which keeps Claude on-rails.

**Real fix:** Already in place. No upgrade planned.

---

## 5. Cost runaway

**Scenario:** A session accidentally burns through credits — infinite
loop, large tool results, or many turns at high token counts.

**How septa handles it:** Weak defenses right now.
- `MAX_ITERATIONS = 10` caps the agent loop length.
- `MAX_TOKENS = 1024` caps each response.
- No per-session token budget, no cost tracking, no alerts.

**Observed in testing:** Typical session costs well under $0.01. Not a
pressing threat in dev. In production, a malicious prompt or runaway
loop could spike cost 100x.

**Real fix (deferred):** Week 16 with Langfuse.
- Count input + output tokens per turn (`response.usage`).
- Sum across the session.
- Cut off at a budget (e.g. 50K tokens, ~$0.50).
- Emit a warning when 80% consumed.

---

## Not in the original plan but worth noting

### Retriever timeout
- **Upstream slowness:** `hybrid-rag-retriever`'s BM25 takes 21-22s per
  query. Fixed by bumping `RETRIEVER_TIMEOUT = 60` in `tools.py`.
- **Documented in:** this repo's `BACKLOG.md` and the retriever's
  `FAILURES.md`.
- **Agent handles it cleanly:** the tool function returns
  `{"error": "retriever timed out after 60s"}` if it blows the limit,
  and the LLM tells the user it couldn't search.

### Classifier out-of-domain requests
- **Not a bug, a feature:** when the user asks about a repo the classifier
  wasn't trained on, it returns `scope_caveat` warning the user. The
  LLM reads this and relays the warning. Intentional design from
  Week 12's agent-callable API work.

### Missing required arguments
- **The LLM asks first.** System prompt instructs: "If the user hasn't
  given you all of these, ASK for them before calling the tool." Tested
  with `classify_issue` — the agent correctly asked for the 4 missing
  fields instead of hallucinating defaults.