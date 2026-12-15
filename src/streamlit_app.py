"""Streamlit entry point for intelligence, memory, and operational dashboards.

Page actions delegate to the Atlas service and storage helpers. Session state
retains the current demo identity, thread, and latest results across rerenders;
it does not authenticate users or replace persistent governed memory.
"""

import os
import json
import uuid

import pandas as pd
import streamlit as st

from dotenv import load_dotenv

load_dotenv()

from atlas_service import run_atlas

from memory_manager import MemoryManager

from memory_storage import open_memory_store

import memory_storage

from telemetry_storage import (
    get_recent_executions,
    get_execution_trace,
    get_operational_metrics,
    get_agent_metrics
)

from evaluation_storage import (
    get_recent_evaluations,
    get_evaluation_metrics
)

from evaluation_engine import EVALUATION_VERSION


# ==================================================
# APPLICATION CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Atlas | AI Intelligence Platform",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded"
)


DEFAULT_QUERY = (
    "What AI adoption strategy should a Kenyan "
    "commercial bank pursue to improve operational "
    "efficiency and customer experience while "
    "managing regulatory and operational risks?"
)


METRIC_LABELS = {
    "task_completion": "Task completion",
    "evidence_coverage": "Evidence coverage",
    "evidence_completeness": "Evidence completeness",
    "citation_validity": "Citation validity",
    "recommendation_citation_coverage":
        "Recommendation citation coverage",
    "recommendation_completeness":
        "Recommendation completeness",
    "critic_acceptance": "Critic acceptance",
    "overall_score": "Overall structural score"
}


# ==================================================
# SESSION STATE
# ==================================================

def initialize_session():
    """Initialize missing session values without discarding existing results."""
    defaults = {
        "user_id": os.getenv(
            "ATLAS_DEMO_USER",
            "atlas-demo"
        ),
        "thread_id": None,
        "last_result": None,
        "last_memory_result": None
    }

    for key, value in defaults.items():

        if key not in st.session_state:

            st.session_state[key] = value

    if st.session_state.thread_id is None:

        st.session_state.thread_id = (
            f"{st.session_state.user_id}:"
            f"{uuid.uuid4().hex}"
        )


initialize_session()


# ==================================================
# SHARED DISPLAY UTILITIES
# ==================================================

def format_percentage(value):
    """Format a percentage score, preserving unavailable samples as N/A."""
    if value is None:

        return "N/A"

    return f"{value:.2f}%"


def format_latency(value):
    """Format milliseconds as ms or seconds, with N/A for missing samples."""
    if value is None:

        return "N/A"

    if value >= 1000:

        return f"{value / 1000:.2f}s"

    return f"{value:.2f}ms"


def display_status(status):
    """Render a result status using consistent success/warning/error styling."""
    label = str(status).replace(
        "_", " "
    ).title()

    if status in (
        "completed",
        "passed"
    ):

        st.success(label)

    elif status in (
        "completed_with_warnings",
        "completed_with_errors",
        "completed_with_search_errors",
        "passed_with_warnings"
    ):

        st.warning(label)

    elif status in (
        "failed",
        "insufficient_evidence"
    ):

        st.error(label)

    else:

        st.info(label)


def display_list(title, items):
    """Render a labeled list only when there are items to display."""
    if not items:

        return

    st.markdown(f"**{title}**")

    for item in items:

        st.write("•", item)


def display_evaluation(evaluation):
    """Render applicable structural scores and explain their factual limits."""
    if not evaluation:

        st.info("No evaluation available.")

        return

    st.metric(
        "Overall structural score",
        format_percentage(
            evaluation["overall_score"]
        )
    )

    st.caption(
        "Deterministic structural evaluation. "
        "Not a measure of factual accuracy."
    )

    for field, label in METRIC_LABELS.items():

        if field == "overall_score":

            continue

        value = evaluation.get(field)

        if value is None:

            st.caption(f"{label}: N/A")

            continue

        st.progress(
            max(0.0, min(value / 100, 1.0)),
            text=(
                f"{label}: "
                f"{format_percentage(value)}"
            )
        )

    with st.expander("Evaluation details"):

        st.json(evaluation.get("details", {}))


# ==================================================
# RESEARCH OUTPUT
# ==================================================

def display_research(research):
    """Render the report, expandable evidence records, and raw research output."""
    if not research:

        st.info("Research was not executed.")

        return

    display_status(research.get("status"))

    summary = research.get("summary")

    if summary:

        st.subheader("Research summary")

        st.markdown(str(summary))

    evidence = research.get("evidence", [])

    st.metric(
        "Evidence records",
        len(evidence)
    )

    for index, source in enumerate(
        evidence,
        start=1
    ):

        title = source.get(
            "title",
            "Untitled source"
        )

        with st.expander(
            f"{index}. {title}"
        ):

            st.write(source.get("snippet", ""))

            st.write(
                "Source:",
                source.get("url", "")
            )

    with st.expander("Raw research output"):

        st.json(research)


# ==================================================
# ANALYSIS OUTPUT
# ==================================================

def display_analysis(analysis):
    """Render analysis categories or indicate that the stage was not executed."""
    if not analysis:

        st.info("Analysis was not executed.")

        return

    display_status(analysis.get("status"))

    sections = {
        "key_insights": "Key insights",
        "business_implications":
            "Business implications",
        "opportunities": "Opportunities",
        "risks": "Risks",
        "evidence_gaps": "Evidence gaps"
    }

    for field, title in sections.items():

        display_list(
            title,
            analysis.get(field, [])
        )


# ==================================================
# STRATEGY OUTPUT
# ==================================================


def display_strategy(strategy, critic):
    """Render recommendations and flag strategies without critic acceptance."""
    if not strategy:

        st.info("Strategy was not executed.")
        return

    display_status(strategy.get("status"))

    if critic.get("status") not in (
        "passed",
        "passed_with_warnings"
    ):

        st.warning(
            "This strategy has not passed verification. "
            "Treat it as an unverified draft."
        )

    st.subheader("Executive summary")

    st.write(
        strategy.get("executive_summary", "")
    )

    st.subheader("Strategic recommendations")

    for index, recommendation in enumerate(
        strategy.get("recommendations", []),
        start=1
    ):

        with st.container(border=True):

            st.markdown(
                f"### {index}. "
                f"{recommendation.get('title', '')}"
            )

            col1, col2 = st.columns(2)

            col1.metric(
                "Priority",
                str(
                    recommendation.get(
                        "priority", "N/A"
                    )
                ).title()
            )

            col2.metric(
                "Time horizon",
                str(
                    recommendation.get(
                        "time_horizon", "N/A"
                    )
                ).replace("_", " ").title()
            )

            st.write(
                recommendation.get(
                    "description", ""
                )
            )

            st.markdown("**Rationale**")

            st.write(
                recommendation.get(
                    "rationale", ""
                )
            )

            display_list(
                "Success metrics",
                recommendation.get(
                    "success_metrics", []
                )
            )

            display_list(
                "Risks",
                recommendation.get("risks", [])
            )

            display_list(
                "Supporting sources",
                recommendation.get(
                    "supporting_sources", []
                )
            )

    display_list(
        "Implementation considerations",
        strategy.get(
            "implementation_considerations", []
        )
    )

    display_list(
        "Assumptions",
        strategy.get("assumptions", [])
    )

    display_list(
        "Limitations",
        strategy.get("limitations", [])
    )


# ==================================================
# CRITIC OUTPUT
# ==================================================

def display_critic(critic):
    """Render deterministic diagnostics without implying factual verification."""
    if not critic:

        st.info("Critic was not executed.")
        return

    display_status(critic.get("status"))

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Checks performed",
        critic.get("checks_performed", 0)
    )

    col2.metric(
        "Errors",
        critic.get("error_count", 0)
    )

    col3.metric(
        "Warnings",
        critic.get("warning_count", 0)
    )

    for issue in critic.get("issues", []):

        message = (
            f"[{issue.get('code', '')}] "
            f"{issue.get('message', '')}"
        )

        if issue.get("severity") == "error":

            st.error(message)

        else:

            st.warning(message)

        if issue.get("recommendation"):

            st.caption(
                issue["recommendation"]
            )

    if critic.get("status") == "passed":

        st.success(
            "All deterministic verification "
            "checks passed."
        )

    st.caption(
        "Critic verification checks structural "
        "integrity and citation provenance. "
        "It does not establish factual accuracy."
    )


# ==================================================
# INTELLIGENCE PAGE
# ==================================================

def intelligence_page():
    """Submit objective-aware requests and display the session's latest result."""
    st.title("Intelligence Workspace")

    st.caption(
        "Research, analyze and develop "
        "evidence-informed strategies."
    )

    with st.form("intelligence_form"):

        objective = st.radio(
            "Workflow objective",
            options=[
                "research",
                "analysis",
                "strategy"
            ],
            index=2,
            horizontal=True,
            format_func=str.title
        )

        descriptions = {
            "research":
                "Collect and summarize evidence.",

            "analysis":
                "Research and identify business insights.",

            "strategy":
                "Research, analyze, recommend and verify."
        }

        st.caption(
            descriptions[objective]
        )

        query = st.text_area(
            "Intelligence request",
            value=DEFAULT_QUERY,
            height=150
        )

        memory_enabled = st.checkbox(
            "Use governed memory context",
            value=False,
            help=(
                "Approved memories can personalize "
                "analysis and strategy. Stored memories "
                "are not passed to the Research Agent."
            )
        )

        submitted = st.form_submit_button(
            "Execute Intelligence Workflow",
            type="primary",
            use_container_width=True
        )

    if submitted:

        if not query.strip():

            st.warning("Enter an intelligence request.")

        else:

            st.session_state.last_result = None

            with st.spinner(
                "Atlas agents are executing. "
                "This may take a moment..."
            ):

                result = run_atlas(
                    query=query,
                    user_id=st.session_state.user_id,
                    thread_id=st.session_state.thread_id,
                    objective=objective,
                    request_mode="intelligence",
                    memory_enabled=memory_enabled
                )

                st.session_state.last_result = result

    result = st.session_state.last_result

    if result is None:

        return

    st.divider()

    st.subheader("Execution results")

    display_status(result["status"])

    st.caption(
        f"Execution ID: {result['execution_id']}"
    )

    workflow = result.get("workflow") or {}

    critic = workflow.get("critic") or {}

    evaluation = result.get("evaluation") or {}

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Execution status",
        result["status"].replace("_", " ").title()
    )

    col2.metric(
        "Critic status",
        str(
            critic.get("status", "N/A")
        ).replace("_", " ").title()
    )

    col3.metric(
        "Structural score",
        format_percentage(
            evaluation.get("overall_score")
        )
    )

    col4.metric(
        "Memories selected",
        result.get("memory_count", 0)
    )

    for warning in result.get("warnings", []):

        st.warning(warning)

    if result.get("status") == "failed":

        st.error(
            result.get(
                "reason",
                "Execution failed."
            )
        )

    tabs = st.tabs([
        "Research",
        "Analysis",
        "Strategy",
        "Critic",
        "Evaluation"
    ])

    with tabs[0]:

        display_research(
            workflow.get("research") or {}
        )

    with tabs[1]:

        display_analysis(
            workflow.get("analysis") or {}
        )

    with tabs[2]:

        display_strategy(
            workflow.get("strategy") or {},
            critic
        )

    with tabs[3]:

        display_critic(critic)

    with tabs[4]:

        display_evaluation(evaluation)

    # Export intelligence outputs without
    # internal memory context or user identifiers.

    export = {
        "execution_id": result["execution_id"],
        "status": result["status"],
        "research": workflow.get("research"),
        "analysis": workflow.get("analysis"),
        "strategy": workflow.get("strategy"),
        "critic": workflow.get("critic"),
        "evaluation": result.get("evaluation"),
        "warnings": result.get("warnings", [])
    }

    st.download_button(
        label="Download intelligence report (JSON)",
        data=json.dumps(
            export,
            indent=2,
            ensure_ascii=False
        ),
        file_name=(
            f"atlas-{result['execution_id']}.json"
        ),
        mime="application/json"
    )


# ==================================================
# MEMORY PAGE
# ==================================================

def memory_page():
    """Process explicit memory instructions and list active approved records."""
    st.title("Intelligent Memory")

    st.caption(
        "Manage governed, persistent user memories."
    )

    st.info(
        "Memory management is explicit. "
        "Intelligence requests do not automatically "
        "create or update memories."
    )

    st.subheader("Manage memory")

    with st.form("memory_form"):

        message = st.text_area(
            "Memory instruction",
            placeholder=(
                "Remember that my preferred "
                "programming language is Python."
            ),
            height=100
        )

        submitted = st.form_submit_button(
            "Process Memory Instruction",
            type="primary",
            use_container_width=True
        )

    with st.expander("Example memory instructions"):

        st.code(
            "Remember that my preferred programming "
            "language is Python.\n\n"
            "I have changed my preferred programming "
            "language from Python to Go.\n\n"
            "Forget my preferred programming language.",
            language="text"
        )

    if submitted:

        if not message.strip():

            st.warning(
                "Enter a memory instruction."
            )

        else:

            with st.spinner(
                "Processing memory governance..."
            ):

                result = run_atlas(
                    query=message,
                    user_id=st.session_state.user_id,
                    thread_id=st.session_state.thread_id,
                    request_mode="memory",
                    memory_enabled=True
                )

                st.session_state.last_memory_result = (
                    result
                )

    result = st.session_state.last_memory_result

    if result:

        st.subheader("Memory operation result")

        memory = result.get("memory") or {}

        display_status(
            memory.get("status", result["status"])
        )

        st.write(
            memory.get(
                "reason",
                result.get("reason", "")
            )
        )

        for warning in result.get("warnings", []):

            st.warning(warning)

        deletion = memory.get("deletion") or {}

        deletion_status = deletion.get("status")

        if deletion_status not in (
            None,
            "no_deletion"
        ):

            st.markdown("**Deletion outcome**")

            if deletion_status == "deleted":

                st.success(
                    "Memory deleted successfully."
                )

            elif deletion_status in (
                "clarification_required",
                "unsupported",
                "not_found"
            ):

                st.warning(
                    deletion.get("reason", "")
                )

            elif deletion_status == "failed":

                st.error(
                    deletion.get("reason", "")
                )

            st.json(deletion)

        persistence = memory.get(
            "persistence", []
        )

        if persistence:

            st.markdown(
                "**Governance and persistence outcomes**"
            )

            st.dataframe(
                pd.DataFrame(persistence),
                use_container_width=True,
                hide_index=True
            )

        elif (
            memory.get("status") == "completed"
            and not memory.get("extracted_count")
        ):

            st.info(
                "No durable memory candidates "
                "were extracted."
            )

        with st.expander("Memory processing details"):

            st.json(memory)

    st.divider()

    st.subheader("Active governed memories")

    try:

        with open_memory_store() as store:

            manager = MemoryManager(store)

            memories = manager.retrieve_memories(
                user_id=st.session_state.user_id
            )

        st.metric(
            "Retrievable memories",
            len(memories)
        )

        if memories:

            st.dataframe(
                pd.DataFrame(memories),
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info(
                "No active governed memories found."
            )

    except Exception as exc:

        st.error(
            "Memory retrieval failed: "
            f"{type(exc).__name__}"
        )

    
# ==================================================
# OBSERVABILITY PAGE
# ==================================================

def observability_page():
    """Show stored execution/agent metrics and selectable traces with load errors."""
    st.title("Observability")

    st.caption(
        "Monitor execution reliability, latency "
        "and agent-level operational performance."
    )

    st.button(
        "Refresh metrics",
        key="refresh_observability"
    )

    try:

        metrics = get_operational_metrics()

        agents = get_agent_metrics()

        executions = get_recent_executions(
            limit=100
        )

    except Exception as exc:

        st.error(
            "Operational metrics unavailable: "
            f"{type(exc).__name__}"
        )

        return

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Intelligence executions",
        metrics["total_executions"]
    )

    col2.metric(
        "Reliability",
        format_percentage(
            metrics["reliability_pct"]
        )
    )

    col3.metric(
        "Failure rate",
        format_percentage(
            metrics["failure_rate_pct"]
        )
    )

    col4.metric(
        "Memory selection rate",
        format_percentage(
            metrics["memory_utilization_pct"]
        )
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Average latency",
        format_latency(
            metrics["average_latency_ms"]
        )
    )

    col2.metric(
        "P50 latency",
        format_latency(
            metrics["p50_latency_ms"]
        )
    )

    col3.metric(
        "P95 latency",
        format_latency(
            metrics["p95_latency_ms"]
        )
    )

    col4.metric(
        "Warning executions",
        metrics["warning_executions"]
    )

    st.caption(
        "Reliability includes executions completed "
        "with warnings. Memory-only operations "
        "are excluded from intelligence KPIs."
    )

    st.divider()

    st.subheader("Execution outcomes")

    outcome_data = pd.DataFrame({
        "Outcome": [
            "Completed",
            "Completed with warnings",
            "Failed"
        ],
        "Executions": [
            metrics["successful_executions"]
            - metrics["warning_executions"],

            metrics["warning_executions"],

            metrics["failed_executions"]
        ]
    })

    if metrics["total_executions"]:

        st.bar_chart(
            outcome_data.set_index("Outcome")
        )

    else:

        st.info(
            "Execute an intelligence workflow "
            "to populate operational metrics."
        )

    st.divider()

    st.subheader("Agent performance")

    if agents:

        agent_df = pd.DataFrame(agents)

        st.dataframe(
            agent_df,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Average component latency (milliseconds)"
        )

        st.bar_chart(
            agent_df.set_index("component")[
                "average_latency_ms"
            ]
        )

    else:

        st.info("No agent telemetry available.")

    st.divider()

    st.subheader("Recent executions")

    if not executions:

        st.info("No execution records available.")
        return

    execution_df = pd.DataFrame(executions)

    st.dataframe(
        execution_df,
        use_container_width=True,
        hide_index=True
    )

    intelligence_df = execution_df[
        execution_df["request_mode"] == "intelligence"
    ].copy()

    if not intelligence_df.empty:

        intelligence_df["started_at"] = (
            pd.to_datetime(
                intelligence_df["started_at"],
                utc=True
            )
        )

        intelligence_df = (
            intelligence_df.sort_values("started_at")
        )

        st.subheader("Execution latency trend")

        st.line_chart(
            intelligence_df.set_index("started_at")[
                "duration_ms"
            ]
        )

    st.divider()

    st.subheader("Execution trace explorer")

    execution_lookup = {
        item["execution_id"]: item
        for item in executions
    }

    selected_id = st.selectbox(
        "Select execution",
        options=list(execution_lookup),
        format_func=lambda execution_id: (
            f"{execution_lookup[execution_id]['objective']} "
            f"| {execution_lookup[execution_id]['status']} "
            f"| {execution_id[:12]}"
        )
    )

    try:

        trace = get_execution_trace(selected_id)

    except Exception as exc:

        st.error(
            "Trace retrieval failed: "
            f"{type(exc).__name__}"
        )

        return

    if trace:

        trace_df = pd.DataFrame(trace)

        st.metric(
            "Recorded spans",
            len(trace)
        )

        st.dataframe(
            trace_df,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Component latency breakdown")

        latency_df = (
            trace_df.groupby("component")[
                "duration_ms"
            ].sum()
        )

        st.bar_chart(latency_df)

        st.caption(
            "Component durations may overlap because "
            "parent spans include child operations. "
            "Do not sum them to calculate total latency."
        )

    else:

        st.info(
            "No spans recorded for this execution."
        )

    
# ==================================================
# EVALUATIONS PAGE
# ==================================================

def evaluations_page():
    """Show version-specific structural metrics and historical evaluation detail."""
    st.title("Evaluation Dashboard")

    st.caption(
        "Deterministic output quality measurement "
        "and historical evaluation trends."
    )

    objective = st.selectbox(
        "Workflow objective",
        options=[
            "strategy",
            "analysis",
            "research"
        ],
        format_func=str.title
    )

    st.caption(
        f"Evaluation methodology: "
        f"Version {EVALUATION_VERSION}"
    )

    st.button(
        "Refresh evaluations",
        key="refresh_evaluations"
    )

    try:

        summary = get_evaluation_metrics(
            objective=objective,
            evaluation_version=EVALUATION_VERSION
        )

        evaluations = get_recent_evaluations(
            limit=100
        )

    except Exception as exc:

        st.error(
            "Evaluation metrics unavailable: "
            f"{type(exc).__name__}"
        )

        return

    metrics = summary["metrics"]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Evaluated executions",
        summary["total_evaluations"]
    )

    col2.metric(
        "Average structural score",
        format_percentage(
            metrics["overall_score"]["average_score"]
        )
    )

    col3.metric(
        "Citation validity",
        format_percentage(
            metrics["citation_validity"]["average_score"]
        )
    )

    col4.metric(
        "Critic acceptance",
        format_percentage(
            metrics["critic_acceptance"]["average_score"]
        )
    )

    st.info(
        "These scores measure deterministic structural "
        "properties. They do not measure factual accuracy, "
        "semantic relevance or hallucination rates."
    )

    st.divider()

    st.subheader("Evaluation dimensions")

    metric_rows = []

    for field, label in METRIC_LABELS.items():

        item = metrics.get(field, {})

        score = item.get("average_score")

        samples = item.get("sample_count", 0)

        metric_rows.append({
            "Metric": label,
            "Average score (%)": score,
            "Samples": samples
        })

        if field == "overall_score":

            continue

        if score is None:

            st.caption(f"{label}: N/A")

        else:

            st.progress(
                max(0.0, min(score / 100, 1.0)),
                text=(
                    f"{label}: "
                    f"{format_percentage(score)} "
                    f"({samples} samples)"
                )
            )

    st.dataframe(
        pd.DataFrame(metric_rows),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    filtered = [
        item for item in evaluations

        if item["objective"] == objective

        and item["evaluation_version"]
        == EVALUATION_VERSION
    ]

    if not filtered:

        st.info(
            "No recent evaluations available "
            "for this objective."
        )

        return

    st.subheader("Historical quality trend")

    evaluation_df = pd.DataFrame(filtered)

    evaluation_df["started_at"] = pd.to_datetime(
        evaluation_df["started_at"],
        utc=True
    )

    evaluation_df = evaluation_df.sort_values(
        "started_at"
    )

    st.line_chart(
        evaluation_df.set_index("started_at")[
            "overall_score"
        ]
    )

    st.subheader("Evaluation history")

    columns = [
        "execution_id",
        "started_at",
        "execution_status",
        "overall_score",
        "task_completion",
        "evidence_coverage",
        "citation_validity",
        "critic_acceptance"
    ]

    st.dataframe(
        evaluation_df[columns],
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Individual evaluation explorer")

    evaluation_lookup = {
        item["execution_id"]: item
        for item in filtered
    }

    selected_id = st.selectbox(
        "Select evaluated execution",
        options=list(evaluation_lookup),
        format_func=lambda execution_id: (
            f"{execution_id[:12]} | "
            f"{evaluation_lookup[execution_id]['overall_score']:.2f}%"
        )
    )

    display_evaluation(
        evaluation_lookup[selected_id]
    )

    
# ==================================================
# SYSTEM PAGE
# ==================================================

def system_page():
    """Explain architecture, safe configuration metadata, storage, and limitations."""
    st.title("System Architecture")

    st.caption(
        "Atlas Multi-Agent AI Intelligence Platform"
    )

    st.subheader("Architecture overview")

    st.graphviz_chart("""
        digraph Atlas {

            graph [
                rankdir=TB,
                bgcolor="transparent",
                pad=0.3
            ];

            node [
                shape=box,
                style="rounded,filled",
                fillcolor="#1E293B",
                color="#64748B",
                fontcolor="#F1F5F9",
                fontname="Helvetica"
            ];

            edge [
                color="#94A3B8",
                fontcolor="#94A3B8",
                fontname="Helvetica"
            ];

            UI [label="Streamlit Interface"];

            Service [label="Atlas Service"];

            Supervisor [label="Supervisor Agent"];

            Research [label="Research Agent"];

            Analysis [label="Analyst Agent"];

            Strategy [label="Strategy Agent"];

            Critic [label="Critic Agent"];

            Memory [label="Intelligent Memory Manager"];

            Governance [label="Memory Governance"];

            Telemetry [label="Telemetry Engine"];

            Evaluation [label="Evaluation Engine"];

            MemoryDB [
                label="memories.db",
                shape=cylinder
            ];

            CheckpointDB [
                label="checkpoints.db",
                shape=cylinder
            ];

            TelemetryDB [
                label="telemetry.db",
                shape=cylinder
            ];

            UI -> Service;

            Service -> Supervisor;

            Supervisor -> Research;

            Research -> Analysis;

            Analysis -> Strategy;

            Strategy -> Critic;

            Service -> Memory;

            Memory -> Governance;

            Governance -> MemoryDB;

            Memory -> Analysis [
                style=dashed,
                label="Approved context"
            ];

            Memory -> Strategy [
                style=dashed
            ];

            Service -> CheckpointDB;

            Service -> Telemetry;

            Service -> Evaluation;

            Telemetry -> TelemetryDB;

            Evaluation -> TelemetryDB;
        }
    """)

    st.caption(
        "Simplified architecture. The Supervisor "
        "controls objective-aware routing and "
        "may terminate a workflow early."
    )

    st.divider()

    st.subheader("Technology stack")

    technologies = [
        {
            "Layer": "Presentation",
            "Technology": "Streamlit"
        },
        {
            "Layer": "Orchestration",
            "Technology": "LangGraph"
        },
        {
            "Layer": "Agent integration",
            "Technology": "LangChain"
        },
        {
            "Layer": "Model provider",
            "Technology": "Groq"
        },
        {
            "Layer": "Research",
            "Technology": "DuckDuckGo Search"
        },
        {
            "Layer": "Structured validation",
            "Technology": "Pydantic"
        },
        {
            "Layer": "Token estimation",
            "Technology": "tiktoken"
        },
        {
            "Layer": "Persistence",
            "Technology": "SQLite"
        },
        {
            "Layer": "Observability",
            "Technology": "ContextVar and SQLite"
        },
        {
            "Layer": "Evaluation",
            "Technology": "Deterministic evaluation engine"
        },
        {
            "Layer": "Deployment target",
            "Technology": "Docker and Jenkins"
        }
    ]

    st.dataframe(
        pd.DataFrame(technologies),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Runtime configuration")

    configuration = {
        "Model": os.getenv(
            "GROQ_MODEL",
            "openai/gpt-oss-120b"
        ),

        "Supervisor mode": os.getenv(
            "SUPERVISOR_MODE",
            "llm"
        ),

        "Groq API key configured": (
            bool(os.getenv("GROQ_API_KEY"))
        ),

        "Evaluation version":
            EVALUATION_VERSION,

        "Data directory":
            str(memory_storage.DATA_DIR),

        "Deployment mode":
            "Single-user demonstration"
    }

    st.json(configuration)

    st.caption(
        "API key values are intentionally not displayed."
    )

    st.divider()

    st.subheader("Persistent storage")

    databases = [
        "memories.db",
        "checkpoints.db",
        "telemetry.db"
    ]

    for database in databases:

        path = memory_storage.DATA_DIR / database

        with st.container(border=True):

            col1, col2, col3 = st.columns(3)

            col1.write(database)

            if path.is_file():

                col2.success("File exists")

                col3.write(
                    f"{path.stat().st_size / 1024:.2f} KB"
                )

            else:

                col2.info("Not initialized")

                col3.write("N/A")

    st.caption(
        "File existence is not a database integrity "
        "or connectivity health check."
    )

    st.divider()

    st.subheader("Current capabilities")

    capabilities = [
        "Objective-aware multi-agent orchestration",
        "Research search guardrails",
        "Structured agent outputs",
        "Token budget management",
        "Deterministic strategy verification",
        "Intelligent memory extraction",
        "Memory conflict resolution",
        "Memory sensitivity and consent governance",
        "Intelligent memory deletion",
        "Persistent execution checkpoints",
        "Execution-level and agent-level telemetry",
        "Versioned deterministic evaluations",
        "Historical operational metrics",
        "Graceful observability failure handling"
    ]

    for capability in capabilities:

        st.write(f"✓ {capability}")

    st.subheader("Known limitations")

    limitations = [
        "Single-user demonstration without authentication.",
        "Provider rate limits may interrupt live workflows.",
        "Evaluation scores do not establish factual accuracy.",
        "Semantic evaluations are not yet implemented.",
        "Memory deletion does not erase historical checkpoints.",
        "Actual provider token costs are not instrumented.",
        "Stored memory context is selected by recency.",
        "No production-grade access control or tenant isolation."
    ]

    for limitation in limitations:

        st.write(f"• {limitation}")


# ==================================================
# SIDEBAR NAVIGATION
# ==================================================

with st.sidebar:

    st.title("🌐 ATLAS")

    st.caption(
        "Multi-Agent AI Intelligence Platform"
    )

    st.divider()

    page = st.radio(
        "Navigation",
        options=[
            "Intelligence",
            "Memory",
            "Observability",
            "Evaluations",
            "System"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("**Session information**")

    st.caption(
        f"Demo user: {st.session_state.user_id}"
    )

    st.caption(
        f"Thread: "
        f"{st.session_state.thread_id[-12:]}"
    )

    if st.button(
        "New session",
        use_container_width=True
    ):

        st.session_state.thread_id = (
            f"{st.session_state.user_id}:"
            f"{uuid.uuid4().hex}"
        )

        st.session_state.last_result = None

        st.session_state.last_memory_result = None

        st.rerun()

    st.caption(
        "New sessions do not delete "
        "persistent memories."
    )

    st.divider()

    st.caption("Atlas MVP | Version 1.0")

    st.caption("Single-user demonstration")


# ==================================================
# APPLICATION ROUTING
# ==================================================

pages = {
    "Intelligence": intelligence_page,
    "Memory": memory_page,
    "Observability": observability_page,
    "Evaluations": evaluations_page,
    "System": system_page
}

pages[page]()




                   