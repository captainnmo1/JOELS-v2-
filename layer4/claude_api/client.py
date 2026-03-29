"""
JOELS Layer 4 — Claude API Client
Handles all communication with the Anthropic Claude API.
"""
from __future__ import annotations
import os
from anthropic import Anthropic
from dotenv import load_dotenv

# Load .env from project root (two levels up from this file)
_env_path = os.path.join(os.path.dirname(__file__), "..", "..", ".env")
load_dotenv(dotenv_path=_env_path)

MODEL = "claude-sonnet-4-6"
MAX_TOKENS = 1024


def get_client() -> Anthropic:
    """Return an authenticated Anthropic client."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError(
            "ANTHROPIC_API_KEY not found. "
            "Make sure your .env file exists in the project root and contains ANTHROPIC_API_KEY=sk-ant-..."
        )
    return Anthropic(api_key=api_key)


def query_claude(
    system_prompt: str,
    rag_context: str,
    user_question: str,
) -> dict:
    """
    Send a query to Claude with system prompt + RAG context + user question.
    Returns a dict with the response text and token usage.
    """
    client = get_client()

    # Compose the user message: RAG context + actual question
    user_message = f"""
Here is the current JOELS flight data for your analysis:

{rag_context}

---

User question: {user_question}
""".strip()

    try:
        response = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=system_prompt,
            messages=[
                {"role": "user", "content": user_message}
            ],
        )

        answer = response.content[0].text if response.content else "No response generated."

        return {
            "answer": answer,
            "model": response.model,
            "usage": {
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
                "total_tokens": response.usage.input_tokens + response.usage.output_tokens,
            },
            "stop_reason": response.stop_reason,
        }

    except Exception as e:
        raise RuntimeError(f"Claude API call failed: {str(e)}")
