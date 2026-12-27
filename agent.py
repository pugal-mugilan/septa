# agent.py
"""
Septa — a from-scratch agent loop in pure Python.

Interactive conversation with Claude. The model can call two tools:
  - classify_issue: predicts GitHub issue resolution time
  - search_docs: hybrid retrieval over indexed documentation

Run:
    python agent.py

Type 'quit' or Ctrl+D to exit.
"""

import json
from datetime import datetime
from pathlib import Path

from anthropic import Anthropic

from config import ANTHROPIC_API_KEY, MODEL, MAX_ITERATIONS, MAX_TOKENS
from tools import TOOLS, TOOL_SCHEMAS


# --- Constants ---
CONVERSATIONS_DIR = Path(__file__).parent / "conversations"
CONVERSATIONS_DIR.mkdir(exist_ok=True)


# --- The system prompt ---
# This is the LLM's "job description". It frames what septa is, what tools
# exist, and how to use them. Changes to this prompt change the agent's
# behavior more than any other single thing.
SYSTEM_PROMPT = """You are Septa, an AI assistant helping OSS maintainers triage \
GitHub issues and find documentation.

You have access to two tools:

1. classify_issue — predicts whether a GitHub issue will be resolved within 7 days.
   Use this when the user asks about triage priority, resolution likelihood, or \
"will this close soon".
   You need: title, body, repo, author_association, user_login, created_at.
   If the user hasn't given you all of these, ASK for them before calling the tool.

2. search_docs — searches a corpus of StackOverflow Q&A (indexed via BM25 + dense \
+ reranker). Returns relevant chunks.
   Use this when the user asks "how to", "why does X", or anything that past \
documentation could answer.

Be direct. If a tool returns an error, tell the user what went wrong rather than \
pretending it worked. If you don't need a tool, don't call one — just answer."""


# --- Anthropic client (created once, reused) ---
client = Anthropic(api_key=ANTHROPIC_API_KEY)

def run_agent(messages: list) -> list:
    """
    Run the agent loop until Claude stops calling tools.

    Takes the current conversation history (messages list), runs one
    complete turn (which may involve multiple tool calls back-and-forth
    with Claude), and returns the updated messages list.

    The caller is responsible for appending the user's new message to
    `messages` before calling this function.
    """
    for iteration in range(MAX_ITERATIONS):
        # --- Job 1: Call the LLM with the full conversation ---
        response = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            tools=TOOL_SCHEMAS,
            messages=messages,
        )

        # --- Was Claude cut off by the token limit? ---
        # A cut-off response may hold a half-written tool call. Keep only the
        # text, so no tool_use is left in history without a tool_result.
        if response.stop_reason == "max_tokens":
            partial = extract_text(response.content)
            notice = f"[Response cut off: hit the {MAX_TOKENS}-token limit.]"
            messages.append({
                "role": "assistant",
                "content": [{"type": "text", "text": f"{partial}\n{notice}".strip()}],
            })
            return messages


        # --- Append Claude's response to the conversation ---
        # We ALWAYS append, whether it's a tool call or final answer.
        # The next iteration (or the user) needs to see what Claude said.
        messages.append({
            "role": "assistant",
            "content": response.content,
        })

        # --- Job 2: Did Claude call a tool, or is it done? ---
        if response.stop_reason != "tool_use":
            # Claude is done. No tool call. Return control to caller.
            return messages

        # --- Job 3: Dispatch every tool call Claude made ---
        # Claude can call multiple tools in one response. We handle all
        # of them before looping back to call the LLM again.
        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                # Skip text blocks that come alongside tool calls
                continue

            tool_name = block.name
            tool_input = block.input
            tool_use_id = block.id

            print(f"  [tool] calling {tool_name}({tool_input})")

            # Dispatch — look up the Python function by name, call it
            if tool_name not in TOOLS:
                result = {"error": f"unknown tool: {tool_name}"}
            else:
                try:
                    result = TOOLS[tool_name](**tool_input)
                except Exception as e:
                    result = {"error": f"tool crashed: {type(e).__name__}: {e}"}

            tool_results.append({
                "type": "tool_result",
                "tool_use_id": tool_use_id,
                "content": json.dumps(result),
            })

        # Append all tool results as a single user message. This is the
        # Anthropic API's convention for returning tool outputs — not a
        # separate message per tool, but one user message with a list
        # of tool_result blocks.
        messages.append({
            "role": "user",
            "content": tool_results,
        })

        # Loop back to call Claude again, now with tool results in context

    # If we hit MAX_ITERATIONS without Claude stopping, bail out.
    # This catches runaway loops (one of your Week 14 failure modes).
    print(f"  [warn] hit MAX_ITERATIONS={MAX_ITERATIONS}, stopping")
    messages.append({
        "role": "assistant",
        "content": [{
            "type": "text",
            "text": f"[Agent stopped: hit max iterations ({MAX_ITERATIONS}).]",
        }],
    })
    return messages

def save_conversation(messages: list) -> Path:
    """
    Save the conversation to a timestamped JSON file.

    Returns the path written to.

    Why JSON: easy to open, easy to diff between runs, and matches
    the exact shape the Anthropic API uses. Debugging a bad agent run
    means reading this file.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    path = CONVERSATIONS_DIR / f"session_{timestamp}.json"

    # Anthropic's content blocks aren't plain dicts — they're Pydantic-ish
    # objects. Convert to dicts before JSON serialization.
    serializable = []
    for msg in messages:
        content = msg["content"]
        if isinstance(content, list):
            content = [
                block if isinstance(block, dict) else block.model_dump()
                for block in content
            ]
        serializable.append({"role": msg["role"], "content": content})

    with open(path, "w") as f:
        json.dump(serializable, f, indent=2, default=str)

    return path

def extract_text(content) -> str:
    """Pull plain text out of Claude's content list for display."""
    if isinstance(content, str):
        return content
    parts = []
    for block in content:
        # block might be a dict (our tool_result) or an SDK object (Claude's response)
        if isinstance(block, dict):
            if block.get("type") == "text":
                parts.append(block["text"])
        else:
            if getattr(block, "type", None) == "text":
                parts.append(block.text)
    return "\n".join(parts).strip()


def main():
    """Interactive CLI loop. Chat with septa until 'quit' or Ctrl+D."""
    print("Septa — agent v0. Type 'quit' or Ctrl+D to exit.\n")

    messages: list = []

    try:
        while True:
            # Read user input
            try:
                user_input = input("you> ").strip()
            except EOFError:
                print()  # newline after Ctrl+D
                break

            if not user_input:
                continue
            if user_input.lower() in ("quit", "exit"):
                break

            # Append user message to conversation history
            messages.append({
                "role": "user",
                "content": user_input,
            })

            # Run the agent loop until Claude stops calling tools
            try:
                messages = run_agent(messages)
            except Exception as e:
                print(f"\n[error] agent crashed: {type(e).__name__}: {e}\n")
                continue

            # Print Claude's final answer
            final = messages[-1]
            text = extract_text(final["content"])
            print(f"\nseptа> {text}\n")

    finally:
        # Always save the conversation, even on crash or Ctrl+C
        if messages:
            path = save_conversation(messages)
            print(f"[saved conversation to {path}]")


if __name__ == "__main__":
    main()