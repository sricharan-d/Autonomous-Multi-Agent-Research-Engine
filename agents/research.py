"""
agents/research.py
Research Agent — searches the web and fetches source content.
"""
from __future__ import annotations

from typing import Any

import structlog
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

from agents.base import BaseAgent, RateLimiter
from config.settings import settings
from graph.state import ResearchState
from tools.search import search_manager
from tools.scraper import scraper

log = structlog.get_logger(__name__)

SYSTEM_PROMPT = """You are an expert research analyst with exceptional skill in finding
authoritative, accurate information on any topic. Your role is to:

1. Identify the most relevant sub-topics and angles to research for the given topic.
2. Formulate 3-5 diverse, targeted search queries to maximise coverage.
3. Return a structured JSON list of search queries.

Focus on:
- Recent information (prefer sources from the last 2 years when available)
- Diverse source types (academic, news, official reports, technical docs)
- Multiple perspectives on controversial topics
- Primary sources over secondary coverage

Output ONLY a valid JSON array of query strings. Example:
["quantum computing hardware 2024", "quantum error correction breakthroughs", "quantum computing commercial applications"]
"""


class ResearchAgent(BaseAgent):
    name = "research_agent"
    rate_limiter = RateLimiter(rate=settings.research_rate_limit)

    def __init__(self) -> None:
        super().__init__()
        self._llm = ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.gemini_api_key,
            temperature=0.3,
        )

    def _generate_queries(self, topic: str, critique: dict | None = None) -> list[str]:
        """Ask LLM to generate diverse search queries for the topic."""
        import json

        context = f"Topic: {topic}"
        if critique and critique.get("issues"):
            gaps = "; ".join(critique.get("issues", []))
            context += f"\n\nPrevious research gaps to address: {gaps}"

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=context),
        ]

        response = self._llm.invoke(messages)
        raw = response.content.strip()

        # Strip markdown code fence if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]

        try:
            queries = json.loads(raw)
            if isinstance(queries, list):
                return queries[:5]
        except Exception:
            # Fallback: split on newlines / commas
            return [q.strip().strip('"') for q in raw.split("\n") if q.strip()][:5]

        return [topic]

    def _run(self, state: ResearchState) -> dict[str, Any]:
        topic = state["topic"]
        critique = state.get("critique", {})

        self._log.info("research_agent.start", topic=topic)

        # Generate search queries (informed by previous critique if iterating)
        queries = self._generate_queries(topic, critique if critique else None)
        self._log.info("research_agent.queries", queries=queries)

        # Collect seen URL hashes to avoid circular references
        seen_hashes = set(state.get("seen_url_hashes", []))

        all_results: list[dict] = []
        new_hashes: list[str] = []

        for query in queries:
            results = search_manager.search(
                query=query,
                seen_urls=seen_hashes,
            )
            for r in results:
                seen_hashes.add(r["url_hash"])
                new_hashes.append(r["url_hash"])

                # Optionally enrich with scraped content
                if not r.get("content") or len(r["content"]) < 200:
                    scraped = scraper.fetch(r["url"], fallback_snippet=r.get("snippet", ""))
                    r["content"] = scraped["content"]
                    r["paywalled"] = scraped["paywalled"]

                all_results.append(r)

        self._log.info("research_agent.done", total_sources=len(all_results))

        return {
            "search_results": all_results,
            "seen_url_hashes": new_hashes,
            "status": "research_complete",
        }
