"""
graph/nodes.py
Node wrapper functions for LangGraph. Each function calls the corresponding agent.
"""
from __future__ import annotations

from typing import Any
import structlog

from graph.state import ResearchState

log = structlog.get_logger(__name__)

# Lazy-loaded singletons to avoid circular imports at module load time
_research_agent = None
_fact_check_agent = None
_synthesis_agent = None
_critic_agent = None
_formatter_agent = None


def _get_research():
    global _research_agent
    if _research_agent is None:
        from agents.research import ResearchAgent
        _research_agent = ResearchAgent()
    return _research_agent


def _get_fact_check():
    global _fact_check_agent
    if _fact_check_agent is None:
        from agents.fact_check import FactCheckAgent
        _fact_check_agent = FactCheckAgent()
    return _fact_check_agent


def _get_synthesis():
    global _synthesis_agent
    if _synthesis_agent is None:
        from agents.synthesis import SynthesisAgent
        _synthesis_agent = SynthesisAgent()
    return _synthesis_agent


def _get_critic():
    global _critic_agent
    if _critic_agent is None:
        from agents.critic import CriticAgent
        _critic_agent = CriticAgent()
    return _critic_agent


def _get_formatter():
    global _formatter_agent
    if _formatter_agent is None:
        from agents.formatter import FormatterAgent
        _formatter_agent = FormatterAgent()
    return _formatter_agent


# ── Node functions ────────────────────────────────────────────────────────────

def research_node(state: ResearchState) -> dict[str, Any]:
    log.info("node.research_start")
    return _get_research().run(state)


def fact_check_node(state: ResearchState) -> dict[str, Any]:
    log.info("node.fact_check_start")
    return _get_fact_check().run(state)


def synthesis_node(state: ResearchState) -> dict[str, Any]:
    log.info("node.synthesis_start")
    return _get_synthesis().run(state)


def critic_node(state: ResearchState) -> dict[str, Any]:
    log.info("node.critic_start")
    return _get_critic().run(state)


def formatter_node(state: ResearchState) -> dict[str, Any]:
    log.info("node.formatter_start")
    return _get_formatter().run(state)
