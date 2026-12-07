from typing import TypedDict, Literal, NotRequired
from langgraph.graph import StateGraph, START, END
from research_agent import run_research, ResearchResult
from analyst_agent import run_analysis, AnalysisResult
from strategy_agent import run_strategy, StrategyResult

class AgentState(TypedDict):
    query: str
    research: NotRequired[ResearchResult]
    analysis: NotRequired[AnalysisResult]
    strategy: NotRequired[StrategyResult]


def supervisor(state: AgentState) -> Literal["research", "analysis", "strategy", "finish"]:
    """Choose the next step without storing routing decisions in shared state."""
    if "research" not in state:
        return "research"
    
    if state["research"]["status"] not in (
        "completed",
        "completed_with_search_errors"
    ):
        print("Research unsuccessful. Ending workflow")
        return "finish"
    
    if "analysis" not in state:
        return "analysis"

    if state["analysis"]["status"] == "failed":
        print("Analysis unsuccessful. Ending workflow")
        return "finish"

    if "strategy" not in state:
        return "strategy"

    if state["strategy"]["status"] == "failed":
        print("Strategy unsuccessful. Ending workflow")
        return "finish"
    
    return "finish"

def research_agent(state: AgentState):
    print("Research agent executing...")

    result = run_research(state["query"])

    return {
        "research": result
    }

def analyst_agent(state: AgentState):
    print("Analyst agent executing.....")
    return {
        "analysis": run_analysis(state["query"], state["research"])
    }


def strategy_agent(state: AgentState):
    print("Strategy agent executing...")
    return {
        "strategy": run_strategy(state["query"], state["research"], state["analysis"])
    }


workflow = StateGraph(AgentState)
workflow.add_node("research", research_agent)
workflow.add_node("analysis", analyst_agent)
workflow.add_node("strategy", strategy_agent)

for source in (START, "research", "analysis", "strategy"):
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

app = workflow.compile()

if __name__ == "__main__":
    # result = app.invoke({
    #     "query": "Analyze AI trends in banking"
    # })

    # print(result)
    query = """
What AI adoption strategy should a commercial
bank pursue in 2026 to improve operational
efficiency and customer experience while
managing regulatory and operational risks?
"""
    for event in app.stream({
        "query": query
    },
    stream_mode="updates"):
        print(event)
