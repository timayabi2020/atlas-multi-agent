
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
    return len(encoding.encode(text))


def estimate_request_tokens(
    messages: list,
    schema: dict,
    max_output_tokens: int
) -> int:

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

    original_context = deepcopy(context)

    snippet_limits = [
        None, 1500, 1000, 500, 250
    ]

    for snippet_limit in snippet_limits:

        working_context = deepcopy(original_context)

        if snippet_limit is not None:

            for evidence in working_context.get(
                "evidence", []
            ):

                snippet = evidence["snippet"]

                if len(snippet) > snippet_limit:
                    evidence["snippet"] = (
                        snippet[:snippet_limit]
                        + " [truncated]"
                    )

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
            f"Estimated request tokens: "
            f"{estimated_tokens}/{max_request_tokens}"
        )

        if estimated_tokens <= max_request_tokens:

            if snippet_limit is not None:
                print(
                    f"Context reduced. "
                    f"Snippet limit: {snippet_limit}"
                )

            return messages, estimated_tokens

    raise ValueError(
        "Request exceeds token budget "
        "after context reduction."
    )
