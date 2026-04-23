"""
graph/edges.py
Conditional edge functions for LangGraph routing logic.
"""
from __future__ import annotations

import structlog
from config.settings import settings
from graph.state import ResearchState

log = structlog.get_logger(__name__)


def route_after_critic(state: ResearchState) -> str:
    """
    Route control after the Critic reviews the report:
    - If critique recommends 'revise' AND under max iterations → back to research
    - Otherwise → proceed to formatter
    """
    critique = state.get("critique", {})
    iteration = state.get("iteration_count", 0)
    recommendation = critique.get("recommendation", "approve")
    errors = state.get("errors", [])

    log.info(
        "edge.route_after_critic",
        recommendation=recommendation,
        iteration=iteration,
        max=settings.max_iterations,
    )

    # Hard-stop on too many errors
    if len(errors) >= 3:
        log.warning("edge.too_many_errors", errors=errors)
        return "formatter"

    # Loop back if critic wants revision and we haven't hit the limit
    if recommendation == "revise" and iteration < settings.max_iterations:
        log.info("edge.revise_loop", iteration=iteration)
        return "research"

    log.info("edge.proceed_to_format")
    return "formatter"
