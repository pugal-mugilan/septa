# tools.py
"""
Tool implementations and schemas for the septa agent.

Each tool is:
  1. A Python function that performs the actual work (HTTP call to a service)
  2. A JSON schema that tells Claude what the tool does and how to call it
  3. An entry in the TOOLS dict so the agent loop can dispatch by name

Design rules:
  - Tool functions NEVER raise. Errors are returned as {"error": "..."} so the
    LLM sees them as tool results and can decide what to do next.
  - Schema field names MUST match Python function parameter names exactly,
    because the agent loop dispatches via TOOLS[name](**arguments).
"""

import requests

from config import CLASSIFIER_URL, RETRIEVER_URL


# --- Timeouts (seconds) ---
CLASSIFIER_TIMEOUT = 10
RETRIEVER_TIMEOUT = 60


# =============================================================================
# Tool functions
# =============================================================================

def call_classifier(
    title: str,
    body: str,
    repo: str,
    author_association: str,
    user_login: str,
    created_at: str,
) -> dict:
    """
    Call the github-issue-triage classifier.

    Returns the classifier's JSON response on success, or
    {"error": "..."} on any failure.
    """
    payload = {
        "title": title,
        "body": body,
        "repo": repo,
        "author_association": author_association,
        "user_login": user_login,
        "created_at": created_at,
    }

    try:
        response = requests.post(
            CLASSIFIER_URL,
            json=payload,
            timeout=CLASSIFIER_TIMEOUT,
        )
    except requests.exceptions.Timeout:
        return {"error": f"classifier timed out after {CLASSIFIER_TIMEOUT}s"}
    except requests.exceptions.ConnectionError as e:
        return {"error": f"classifier unreachable: {str(e)[:200]}"}
    except requests.exceptions.RequestException as e:
        return {"error": f"classifier request failed: {str(e)[:200]}"}

    if response.status_code != 200:
        return {
            "error": (
                f"classifier returned status {response.status_code}: "
                f"{response.text[:200]}"
            )
        }

    try:
        return response.json()
    except ValueError:
        return {"error": f"classifier returned non-JSON: {response.text[:200]}"}


def search_docs(query: str, top_k: int = 5) -> dict:
    """
    Call the hybrid-rag-retriever to search documentation.

    Returns the retriever's JSON response on success, or
    {"error": "..."} on any failure.
    """
    payload = {"query": query, "top_k": top_k}

    try:
        response = requests.post(
            RETRIEVER_URL,
            json=payload,
            timeout=RETRIEVER_TIMEOUT,
        )
    except requests.exceptions.Timeout:
        return {"error": f"retriever timed out after {RETRIEVER_TIMEOUT}s"}
    except requests.exceptions.ConnectionError as e:
        return {"error": f"retriever unreachable: {str(e)[:200]}"}
    except requests.exceptions.RequestException as e:
        return {"error": f"retriever request failed: {str(e)[:200]}"}

    if response.status_code != 200:
        return {
            "error": (
                f"retriever returned status {response.status_code}: "
                f"{response.text[:200]}"
            )
        }

    try:
        return response.json()
    except ValueError:
        return {"error": f"retriever returned non-JSON: {response.text[:200]}"}


# =============================================================================
# Tool schemas — sent to Claude so it knows what tools exist
# =============================================================================

TOOL_SCHEMAS = [
    {
        "name": "classify_issue",
        "description": (
            "Predicts whether a GitHub issue will be closed as completed within "
            "7 days (168 hours) of being opened. Returns a probability, a "
            "confidence band (low/medium/high), the top contributing features, "
            "and a scope caveat that flags when the prediction is less reliable "
            "(e.g. out-of-domain repos). Use this whenever the user asks about "
            "an issue's likely resolution time, triage priority, or whether an "
            "issue is likely to be resolved quickly."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "title": {
                    "type": "string",
                    "description": "The title of the GitHub issue.",
                },
                "body": {
                    "type": "string",
                    "description": (
                        "The full text body of the GitHub issue, as written by "
                        "the reporter."
                    ),
                },
                "repo": {
                    "type": "string",
                    "description": (
                        "The repository the issue belongs to, in "
                        "'owner/name' format (e.g. 'pytorch/pytorch'). "
                        "The classifier was trained on transformers, pytorch, "
                        "and langchain; other repos will yield lower-confidence "
                        "predictions."
                    ),
                },
                "author_association": {
                    "type": "string",
                    "description": (
                        "The GitHub author's association with the repo. "
                        "One of: 'MEMBER', 'OWNER', 'COLLABORATOR', "
                        "'CONTRIBUTOR', 'FIRST_TIME_CONTRIBUTOR', 'NONE'."
                    ),
                },
                "user_login": {
                    "type": "string",
                    "description": "The GitHub username of the issue reporter.",
                },
                "created_at": {
                    "type": "string",
                    "description": (
                        "The ISO 8601 timestamp when the issue was created "
                        "(e.g. '2026-09-08T14:23:01Z')."
                    ),
                },
            },
            "required": [
                "title",
                "body",
                "repo",
                "author_association",
                "user_login",
                "created_at",
            ],
        },
    },
    {
        "name": "search_docs",
        "description": (
            "Searches a documentation corpus using hybrid retrieval "
            "(BM25 + dense embeddings + reranking) and returns the most "
            "relevant chunks. Use this when the user asks about how something "
            "works, past issues, error messages, or anything that could "
            "plausibly be answered by existing documentation."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "A natural language search query describing what to "
                        "find. Rich, specific queries retrieve better than "
                        "short keyword ones."
                    ),
                },
                "top_k": {
                    "type": "integer",
                    "description": (
                        "Number of relevant chunks to return. Default 5. "
                        "Use higher (10-20) for broad exploration, lower "
                        "(3) when you already know roughly what you're "
                        "looking for."
                    ),
                },
            },
            "required": ["query"],
        },
    },
]


# =============================================================================
# Dispatcher — maps LLM-emitted tool names to Python functions
# =============================================================================

TOOLS = {
    "classify_issue": call_classifier,
    "search_docs": search_docs,
}


if __name__ == "__main__":
    print("--- classifier ---")
    print(call_classifier(
        title="Memory leak when training with DataLoader",
        body="I'm seeing RSS grow unbounded when iterating over DataLoader with num_workers>0.",
        repo="pytorch/pytorch",
        author_association="CONTRIBUTOR",
        user_login="testuser",
        created_at="2026-12-22T14:00:00Z",
    ))
    print("\n--- retriever ---")
    print(search_docs("how to read a csv in python", top_k=3))