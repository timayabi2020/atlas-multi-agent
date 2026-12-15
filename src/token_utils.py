"""Estimate model request budgets and reduce evidence without mutating inputs.

These are local token estimates, not provider usage accounting or a rolling
rate limiter. The estimate reserves space for the schema and maximum output.
"""

import json
import tiktoken

from copy import deepcopy
from langchain_core.messages import (
    SystemMessage,
    HumanMessage
)

encoding = tiktoken.get_encoding("o200k_harmony")

TPM_LIMIT = 8000
TOKEN_SAFETY_MARGIN = 500
MAX_REQUEST_TOKENS = TPM_LIMIT - TOKEN_SAFETY_MARGIN


def count_tokens(text: str) -> int:
    """Count text tokens using the o200k_harmony tokenizer."""
    return len(encoding.encode(text))


def estimate_request_tokens(
    messages: list,
    schema: dict,
    max_output_tokens: int
) -> int:
    """Sum message text, compact schema JSON, and the reserved output budget."""
    prompt_tokens = sum(
        count_tokens(message.content)
        for message in messages
    )

    schema_tokens = count_tokens(
        json.dumps(schema, separators=(",", ":"))
    )

    return (
        prompt_tokens
        + schema_tokens
        + max_output_tokens
    )



def build_budgeted_messages(
    system_prompt: str,
    context: dict,
    schema: dict,
    max_output_tokens: int,
    max_request_tokens: int = MAX_REQUEST_TOKENS
) -> tuple[list, int]:
    """Return messages and their estimated total tokens within the given budget.

    Try progressively shorter snippets, then fewer sources, starting each
    profile from a fresh copy. Raise ValueError if no reduction profile fits;
    never truncate unrelated context or mutate the caller's data.
    """
    original_context = deepcopy(context)

    reduction_profiles = [
        (None, None),
        (None, 1000),
        (None, 500),
        (None, 250),
        (10, 250),
        (7, 250),
        (5, 250),
        (3, 250),
        (1, 250)
    ]

    for max_sources, snippet_limit in reduction_profiles:

        working_context = deepcopy(original_context)

        evidence = working_context.get("evidence", [])

        if max_sources is not None:
            evidence = evidence[:max_sources]

        if snippet_limit is not None:

            for item in evidence:

                if len(item["snippet"]) > snippet_limit:
                    item["snippet"] = (
                        item["snippet"][:snippet_limit]
                        + " [truncated]"
                    )

        working_context["evidence"] = evidence

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(
                content=json.dumps(
                    working_context,
                    ensure_ascii=False,
                    separators=(",", ":")
                )
            )
        ]

        estimated_tokens = estimate_request_tokens(
            messages,
            schema,
            max_output_tokens
        )

        print(
            f"Sources: {len(evidence)} | "
            f"Snippet limit: {snippet_limit} | "
            f"Estimated tokens: "
            f"{estimated_tokens}/{max_request_tokens}"
        )

        if estimated_tokens <= max_request_tokens:

            if max_sources is not None or snippet_limit is not None:
                print("Context reduction applied.")

            return messages, estimated_tokens

    raise ValueError(
        "Request exceeds token budget "
        "after context reduction."
    )
