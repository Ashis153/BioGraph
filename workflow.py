from langgraph.graph import StateGraph, END
from schema import AgentState
from agents import scientific_agent, self_reflection_critic, synthesis_agent

def route_after_critic(state: AgentState) -> str:
    return "synthesize"

builder = StateGraph(AgentState)

builder.add_node("scientific_agent", scientific_agent)
builder.add_node("critic", self_reflection_critic)
builder.add_node("synthesize", synthesis_agent)

builder.set_entry_point("scientific_agent")
builder.add_edge("scientific_agent", "critic")

builder.add_conditional_edges(
    "critic",
    route_after_critic,
    {
        "synthesize": "synthesize"
    }
)

builder.add_edge("synthesize", END)

rag_agent_workflow = builder.compile()