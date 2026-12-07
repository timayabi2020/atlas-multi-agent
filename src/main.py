from typing import TypedDict, Literal, NotRequired
from langgraph.graph import StateGraph, START, END
from research_agent import run_research, ResearchResult
from analyst_agent import run_analysis, AnalysisResult

class AgentState(TypedDict):
    query: str
    research: NotRequired[ResearchResult]
    analysis: NotRequired[AnalysisResult]


def supervisor(state: AgentState) -> Literal["research", "analysis", "finish"]:
    """Choose the next step without storing routing decisions in shared state."""
    if not state.get("research"):
        return "research"
    
    if state["research"]["status"] not in (
        "completed",
        "completed_with_search_errors"
    ):
        print("Research unsuccessful. Ending workflow")
        return "finish"
    
    if not state.get("analysis"):
        return "analysis"
    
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

workflow = StateGraph(AgentState)
workflow.add_node("research", research_agent)
workflow.add_node("analysis", analyst_agent)

for source in (START, "research", "analysis"):
    workflow.add_conditional_edges(
        source,
        supervisor,
        {
            "research": "research",
            "analysis": "analysis",
            "finish": END
        }
    )

app = workflow.compile()

if __name__ == "__main__":
    result = app.invoke({
        "query": "Analyze AI trends in banking"
    })

    print(result)
