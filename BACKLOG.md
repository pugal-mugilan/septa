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