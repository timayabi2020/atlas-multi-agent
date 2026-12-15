"""Collect context-local execution spans without recording request payloads.

Decorators preserve return values and re-raise exceptions. Without an active
session they call through normally; persistence is handled by telemetry_storage.
"""

import uuid

from time import perf_counter
from functools import wraps
from contextvars import ContextVar
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import TypedDict, Literal


TelemetryStatus = Literal[
    "completed",
    "completed_with_warnings",
    "failed",
    "skipped"
]


# Store exception type only, never messages, arguments, or model/memory content.
class TelemetryEvent(TypedDict):

    execution_id: str
    span_id: str
    parent_span_id: str | None

    component: str
    started_at: str
    duration_ms: float

    status: TelemetryStatus
    error_type: str | None


class TelemetryCollector:
    """Accumulate metadata-only span events for a single execution."""

    def __init__(self, execution_id: str):
        """Create an empty trace associated with the caller's execution ID."""
        self.execution_id = execution_id
        self.events: list[TelemetryEvent] = []

    def record(self, event: TelemetryEvent):
        """Append a span event to the in-memory trace without persisting it."""
        self.events.append(event)

    def get_events(self) -> list[TelemetryEvent]:
        """Return event copies so consumers cannot mutate the collected trace."""
        return [
            event.copy()
            for event in self.events
        ]


active_collector: ContextVar[
    TelemetryCollector | None
] = ContextVar(
    "active_collector",
    default=None
)


active_span: ContextVar[
    str | None
] = ContextVar(
    "active_span",
    default=None
)


@contextmanager
def telemetry_session(execution_id: str):
    """Yield a fresh collector and restore the previous context on every exit.

    Resetting ContextVar tokens also preserves enclosing sessions when calls
    are nested or an instrumented operation raises.
    """
    collector = TelemetryCollector(execution_id)

    collector_token = active_collector.set(
        collector
    )

    span_token = active_span.set(None)

    try:

        yield collector

    finally:

        active_span.reset(span_token)

        active_collector.reset(
            collector_token
        )


def resolve_status(result) -> TelemetryStatus:
    """Map agent and governed-persistence results to span outcomes."""

    if not isinstance(result, dict):

        return "completed"

    if result.get("operation") == "FAILED":

        return "failed"

    status = result.get("status")

    if status == "memory_processed":

        memory = result.get("memory") or {}

        if memory.get("status") == "completed_with_errors":
            return "completed_with_warnings"

        if memory.get("status") == "disabled":
            return "skipped"

    if status in (
        "failed",
        "insufficient_evidence"
    ):

        return "failed"

    if status in (
        "completed_with_errors",
        "completed_with_warnings",
        "completed_with_search_errors",
        "passed_with_warnings"
    ):

        return "completed_with_warnings"

    if status in (
        "disabled",
        "skipped"
    ):

        return "skipped"

    return "completed"


def trace_operation(component: str):
    """Decorate a synchronous operation with a timed, parent-linked span.

    Returned statuses determine the span outcome. Exceptions retain their
    original propagation, while the finally block records a failed span and
    restores the parent span.
    """
    def decorator(function):

        @wraps(function)
        def wrapper(*args, **kwargs):

            collector = active_collector.get()

            # Preserve normal execution when
            # telemetry has not been initialized.

            if collector is None:

                return function(*args, **kwargs)

            span_id = uuid.uuid4().hex

            parent_span_id = active_span.get()

            span_token = active_span.set(
                span_id
            )

            started_at = datetime.now(
                timezone.utc
            ).isoformat()

            start = perf_counter()

            status: TelemetryStatus = "completed"

            error_type = None

            try:

                result = function(
                    *args,
                    **kwargs
                )

                status = resolve_status(result)

                return result

            except Exception as exc:

                status = "failed"

                error_type = type(exc).__name__

                raise

            finally:

                duration_ms = (
                    perf_counter() - start
                ) * 1000

                event: TelemetryEvent = {
                    "execution_id":
                        collector.execution_id,

                    "span_id": span_id,

                    "parent_span_id":
                        parent_span_id,

                    "component": component,

                    "started_at": started_at,

                    "duration_ms":
                        round(duration_ms, 3),

                    "status": status,

                    "error_type": error_type
                }

                collector.record(event)

                active_span.reset(span_token)

        return wrapper

    return decorator
