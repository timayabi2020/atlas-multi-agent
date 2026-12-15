
import uuid
import json

from typing import TypedDict, Literal

from main import build_workflow, AgentState

from supervisor_agent import WorkflowObjective

from memory_manager import (
    MemoryManager,
    MemoryProcessingResult
)

from memory_storage import (
    open_memory_store,
    open_checkpointer
)
from time import perf_counter
from datetime import datetime, timezone

from telemetry import (
    telemetry_session,
    trace_operation
)

from telemetry_storage import save_execution

from evaluation_engine import (
    evaluate_workflow,
    EvaluationResult
)

from evaluation_storage import (
    save_evaluation
)


RequestMode = Literal[
    "intelligence",
    "memory"
]


class AtlasResult(TypedDict):

    status: Literal[
        "completed",
        "completed_with_warnings",
        "failed",
        "memory_processed"
    ]

    user_id: str
    thread_id: str
    execution_id: str

    memory: MemoryProcessingResult | None
    memory_count: int

    workflow: AgentState | None

    warnings: list[str]
    reason: str
    evaluation: EvaluationResult | None

@trace_operation("atlas_service")
def _run_atlas(
    query: str,
    user_id: str,
    thread_id: str | None = None,
    objective: WorkflowObjective = "strategy",
    request_mode: RequestMode = "intelligence",
    memory_enabled: bool = True,
    *,
    execution_id: str
) -> AtlasResult:


    if thread_id is None:

        thread_id = f"{user_id}:{uuid.uuid4().hex}"

    message_id = uuid.uuid4().hex

    result: AtlasResult = {
        "status": "failed",
        "user_id": user_id,
        "thread_id": thread_id,
        "execution_id": execution_id,
        "memory": None,
        "memory_count": 0,
        "workflow": None,
        "warnings": [],
        "reason": "",
        "evaluation": None
    }

    try:

        # 1. Validate application request

        MemoryManager.validate_identity(
            user_id,
            thread_id,
            message_id
        )

        if (
            not isinstance(query, str)
            or not query.strip()
        ):

            raise ValueError("Query must not be blank.")

        if objective not in (
            "research",
            "analysis",
            "strategy"
        ):

            raise ValueError("Invalid workflow objective.")

        if request_mode not in (
            "intelligence",
            "memory"
        ):

            raise ValueError("Invalid request mode.")

        if not isinstance(memory_enabled, bool):

            raise ValueError("Invalid memory setting.")

        memory_context = "[]"

        # 2. Initialize persistent memory

        with open_memory_store() as store:

            manager = MemoryManager(store)

            # Explicit memory-management requests
            # do not trigger the intelligence workflow.

            if request_mode == "memory":

                memory_result = manager.process_message(
                    user_id=user_id,
                    user_message=query,
                    thread_id=thread_id,
                    message_id=message_id,
                    memory_enabled=memory_enabled
                )

                result["memory"] = memory_result

                result["status"] = (
                    "failed"
                    if memory_result["status"] == "failed"
                    else "memory_processed"
                )

                result["reason"] = memory_result["reason"]

                return result

            # 3. Process memory for intelligence requests

            if memory_enabled:

                memory_result = manager.process_message(
                    user_id=user_id,
                    user_message=query,
                    thread_id=thread_id,
                    message_id=message_id,
                    memory_enabled=True
                )

                result["memory"] = memory_result

                # Stop if the user requested deletion.

                if (
                    memory_result["status"]
                    == "deletion_processed"
                ):

                    result["status"] = "memory_processed"
                    result["reason"] = memory_result["reason"]

                    return result

                # Fail closed when memory processing fails.
                # Do not inject potentially stale memories.

                if memory_result["status"] in (
                    "failed",
                    "completed_with_errors"
                ):

                    result["warnings"].append(
                        "Memory processing encountered errors. "
                        "Continuing without stored memory."
                    )

                else:

                    try:

                        memory_context = (
                            manager.build_memory_context(
                                user_id=user_id,
                                max_memories=10,
                                max_tokens=500
                            )
                        )

                    except Exception:

                        result["warnings"].append(
                            "Memory retrieval failed. "
                            "Continuing without stored memory."
                        )

                        memory_context = "[]"

            result["memory_count"] = len(
                json.loads(memory_context)
            )

        # 4. Prepare intelligence workflow

        initial_state: AgentState = {
            "query": query,
            "objective": objective,
            "memory_context": memory_context
        }

        # Unique checkpoint thread per execution prevents
        # stale research or strategy state from previous runs.

        config = {
            "configurable": {
                "thread_id": (
                    f"{thread_id}:{execution_id}"
                )
            }
        }

        # 5. Execute with persistent checkpointing

        with open_checkpointer() as checkpointer:

            app = build_workflow(
                checkpointer=checkpointer
            )

            workflow_result = app.invoke(
                initial_state,
                config=config
            )

        result["workflow"] = workflow_result

        # 6. Evaluate requested workflow objective

        research = workflow_result.get("research", {})

        if research.get("status") not in (
            "completed",
            "completed_with_search_errors"
        ):

            result["reason"] = "Research did not complete."

            return result

        if research["status"] == "completed_with_search_errors":

            result["warnings"].append(
                "Research completed with search errors."
            )

        if objective in ("analysis", "strategy"):

            analysis = workflow_result.get("analysis", {})

            if analysis.get("status") != "completed":

                result["reason"] = "Analysis did not complete."

                return result

        if objective == "strategy":

            strategy = workflow_result.get("strategy", {})

            if strategy.get("status") != "completed":

                result["reason"] = "Strategy did not complete."

                return result

            critic = workflow_result.get("critic", {})

            if critic.get("status") not in (
                "passed",
                "passed_with_warnings"
            ):

                result["reason"] = (
                    "Strategy verification failed."
                )

                return result

            if critic["status"] == "passed_with_warnings":

                result["warnings"].append(
                    "Critic identified verification warnings."
                )

        # 7. Return application outcome

        result["status"] = (
            "completed_with_warnings"
            if result["warnings"]
            else "completed"
        )

        result["reason"] = "Atlas workflow completed."

        return result

    except Exception as exc:

        print(
            "Atlas execution failed: "
            f"{type(exc).__name__}"
        )

        result["reason"] = (
            "Atlas could not complete the request."
        )

        return result


def run_atlas(
    query: str,
    user_id: str,
    thread_id: str | None = None,
    objective: WorkflowObjective = "strategy",
    request_mode: RequestMode = "intelligence",
    memory_enabled: bool = True
) -> AtlasResult:

    execution_id = uuid.uuid4().hex

    started_at = datetime.now(
        timezone.utc
    ).isoformat()

    start = perf_counter()

    with telemetry_session(
        execution_id
    ) as collector:

        result = _run_atlas(
            query=query,
            user_id=user_id,
            thread_id=thread_id,
            objective=objective,
            request_mode=request_mode,
            memory_enabled=memory_enabled,
            execution_id=execution_id
        )

    if (
        request_mode == "intelligence"

        and result["status"] != "memory_processed"

        and result["workflow"] is not None
    ):

        try:

            result["evaluation"] = evaluate_workflow(
                workflow=result["workflow"],
                objective=objective
            )

        except Exception as exc:

            print(
                "Evaluation failed: "
                f"{type(exc).__name__}"
            )

            result["warnings"].append(
                "Workflow evaluation could not be completed."
            )

            if result["status"] == "completed":

                result["status"] = (
                    "completed_with_warnings"
                )

        duration_ms = round(
            (perf_counter() - start) * 1000,
            3
        )

        workflow = result.get("workflow") or {}

        critic = workflow.get("critic") or {}

        execution = {
            "execution_id": execution_id,
            "started_at": started_at,
            "duration_ms": duration_ms,
            "objective": (
                objective
                if objective in (
                    "research", "analysis", "strategy"
                )
                else "invalid"
            ),
            "request_mode": (
                request_mode
                if request_mode in (
                    "intelligence", "memory"
                )
                else "invalid"
            ),
            "status": result["status"],
            "memory_count": result["memory_count"],
            "critic_status": critic.get("status"),
            "warning_count": len(result["warnings"])
        }

        events = collector.get_events()

    try:

        save_execution(
            execution=execution,
            events=events
        )

        if result["evaluation"] is not None:

            try:

                save_evaluation(
                    execution_id=execution_id,
                    evaluation=result["evaluation"]
                )

            except Exception as exc:

                print(
                    "Evaluation persistence failed: "
                    f"{type(exc).__name__}"
                )

                result["warnings"].append(
                    "Evaluation could not be persisted."
                )

                if result["status"] == "completed":

                    result["status"] = (
                        "completed_with_warnings"
                    )

    except Exception as exc:

        # Telemetry failure must not cause
        # an otherwise successful AI request to fail.

        print(
            "Telemetry persistence failed: "
            f"{type(exc).__name__}"
        )

        result["warnings"].append(
            "Execution telemetry could not be persisted."
        )

        if result["status"] == "completed":

            result["status"] = (
                "completed_with_warnings"
            )

    return result

