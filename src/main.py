"""Assemble the objective-aware LangGraph workflow and its node adapters.

Use atlas_service.run_atlas for the application boundary. Running this module
directly executes the embedded example without the service's persistence wrapper.
"""

from typing import TypedDict, Literal, NotRequired

from langgraph.graph import StateGraph, START, END

from research_agent import run_research, ResearchResult
from analyst_agent import run_analysis, AnalysisResult
from strategy_agent import run_strategy, StrategyResult

from supervisor_agent import (
    run_supervisor,
    WorkflowContext,
    WorkflowObjective
)

from critic_agent import run_critic, CriticResult


# Per-execution state: missing result keys identify stages that have not run.
class AgentState(TypedDict):

    query: str
    objective: WorkflowObjective

    memory_context: NotRequired[str]

    research: NotRequired[ResearchResult]
    analysis: NotRequired[AnalysisResult]
    strategy: NotRequired[StrategyResult]
    critic: NotRequired[CriticResult]


def supervisor(
    state: AgentState
) -> Literal[
    "research",
    "analysis",
    "strategy",
    "finish"
]:
    """Translate stage statuses into the supervisor's next routing label."""

    context: WorkflowContext = {
        "query": state["query"],

        "objective": state["objective"],

        "research_status": (
            state["research"]["status"]
            if "research" in state
            else None
        ),

        "analysis_status": (
            state["analysis"]["status"]
            if "analysis" in state
            else None
        ),

        "strategy_status": (
            state["strategy"]["status"]
            if "strategy" in state
            else None
        )
    }

    decision = run_supervisor(context)

    print(
        f"Supervisor [{decision['decision_source']}]: "
        f"{decision['reason']}"
    )

    return decision["next_agent"]


def research_agent(state: AgentState):
    """Run research for the query without forwarding stored user memories."""
    print("Research agent executing...")

    return {
        "research": run_research(
            state["query"]
        )
    }


def analyst_agent(state: AgentState):
    """Analyze this execution's research with optional approved memory context."""
    print("Analyst agent executing...")

    return {
        "analysis": run_analysis(
            state["query"],
            state["research"],
            memory_context=state.get(
                "memory_context", "[]"
            )
        )
    }


def strategy_agent(state: AgentState):
    """Build recommendations from this execution's research and analysis."""
    print("Strategy agent executing...")

    return {
        "strategy": run_strategy(
            state["query"],
            state["research"],
            state["analysis"],
            memory_context=state.get(
                "memory_context", "[]"
            )
        )
    }


def critic_agent(state: AgentState):
    """Check the strategy against the exact sources retained in its model input."""
    print("Critic agent executing...")

    result = run_critic(
        research_result=state["research"],
        strategy_result=state["strategy"],
        supplied_source_urls=state["strategy"].get(
            "supplied_source_urls"
        )
    )

    print(f"Critic status: {result['status']}")
    print(f"Checks performed: {result['checks_performed']}")
    print(f"Errors: {result['error_count']}")
    print(f"Warnings: {result['warning_count']}")

    return {"critic": result}


def route_after_strategy(
    state: AgentState
) -> Literal["critic", "finish"]:
    """Skip verification when strategy generation failed."""
    if state["strategy"]["status"] == "completed":

        return "critic"

    return "finish"


def build_workflow(checkpointer=None):
    """Compile the workflow using an optional caller-managed checkpointer.

    Supervisor routing runs at entry and after research/analysis. A completed
    strategy runs the critic exactly once before the graph terminates.
    """
    workflow = StateGraph(AgentState)

    workflow.add_node("research", research_agent)
    workflow.add_node("analysis", analyst_agent)
    workflow.add_node("strategy", strategy_agent)
    workflow.add_node("critic", critic_agent)

    for source in (
        START,
        "research",
        "analysis"
    ):

        workflow.add_conditional_edges(
            source,
            supervisor,
            {
                "research": "research",
                "analysis": "analysis",
                "strategy": "strategy",
                "finish": END
            }
        )

    workflow.add_conditional_edges(
        "strategy",
        route_after_strategy,
        {
            "critic": "critic",
            "finish": END
        }
    )

    workflow.add_edge("critic", END)

    return workflow.compile(
        checkpointer=checkpointer
    )


# Preserve compatibility with existing automated tests.
app = build_workflow()


if __name__ == "__main__":

    query = """
    What AI adoption strategy should a commercial
    bank pursue in 2026 to improve operational
    efficiency and customer experience while
    managing regulatory and operational risks?
    """

    for event in app.stream(
        {
            "query": query,
            "objective": "strategy"
        },
        stream_mode="updates"
    ):

        print(event)
