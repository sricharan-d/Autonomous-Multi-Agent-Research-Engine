"""
graph/workflow.py
Assembles and compiles the LangGraph StateGraph pipeline.
"""
from __future__ import annotations

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from graph.state import ResearchState
from graph.nodes import (
    research_node,
    fact_check_node,
    synthesis_node,
    critic_node,
    formatter_node,
)
from graph.edges import route_after_critic


def build_graph(use_checkpointer: bool = True):
    """
    Build and compile the research pipeline graph.

    Graph topology:
       research → fact_check → synthesis → critic
                                               ↓ (approve)
                                           formatter → END
                                               ↑ (revise, < max_iter)
                                           research ←┘

    Args:
        use_checkpointer: If True, attach MemorySaver for state persistence.

    Returns:
        Compiled LangGraph runnable.
    """
    graph = StateGraph(ResearchState)

    # Register nodes
    graph.add_node("research", research_node)
    graph.add_node("fact_check", fact_check_node)
    graph.add_node("synthesis", synthesis_node)
    graph.add_node("critic", critic_node)
    graph.add_node("formatter", formatter_node)

    # Define the linear edges
    graph.set_entry_point("research")
    graph.add_edge("research", "fact_check")
    graph.add_edge("fact_check", "synthesis")
    graph.add_edge("synthesis", "critic")

    # Conditional edge from critic: approve → formatter, revise → research
    graph.add_conditional_edges(
        "critic",
        route_after_critic,
        {
            "research": "research",
            "formatter": "formatter",
        },
    )

    graph.add_edge("formatter", END)

    # Compile with optional checkpointer
    if use_checkpointer:
        checkpointer = MemorySaver()
        return graph.compile(checkpointer=checkpointer)
    return graph.compile()


# Pre-built singleton
research_pipeline = build_graph()
