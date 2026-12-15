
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

    print("Research agent executing...")

    return {
        "research": run_research(
            state["query"],
            memory_context=state.get(
                "memory_context", "[]"
            )
        )
    }


def analyst_agent(state: AgentState):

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

    if state["strategy"]["status"] == "completed":

        return "critic"

    return "finish"


def build_workflow(checkpointer=None):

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
