"""
agents/fact_check.py
Fact-Check Agent — extracts claims and assigns confidence scores.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any

import structlog
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

from agents.base import BaseAgent, RateLimiter
from config.settings import settings
from graph.state import ResearchState

log = structlog.get_logger(__name__)

SYSTEM_PROMPT = """You are a rigorous fact-checker and epistemologist. Given a set of source
documents retrieved from the web, your job is to:

1. Extract distinct factual CLAIMS from the sources.
2. Cross-reference each claim across ALL available sources.
3. Assign a confidence score (0.0–1.0) based on:
   - Number of independent sources that confirm the claim (more → higher)
   - Source authority/reputation (academic/official → higher)
   - Internal consistency (conflicting details → lower)
   - Recency (>2 years old → cap at 0.7 and flag as potentially outdated)
   - Single source only → cap at 0.5 and flag as "single_source"

4. Classify each claim:
   - "verified": ≥2 independent sources agree, high-quality sources, recent
   - "disputed": Sources explicitly contradict each other
   - "unverified": Only one source, or low-confidence sources

5. Detect and flag:
   - Conflicting information: note what conflicts
   - Outdated information (>2 years): add "outdated" flag
   - Paywalled/limited sources: add "limited_access" flag

Return ONLY a valid JSON array. Each element must have:
{
  "text": "The factual claim as a clear declarative sentence",
  "sources": ["url1", "url2"],
  "confidence": 0.85,
  "status": "verified",
  "flags": [],
  "conflict_note": ""
}

Extract 5-15 key claims. Focus on the most significant and verifiable facts.
"""

# Heuristic: date patterns to check if content is outdated
_DATE_PATTERN = re.compile(
    r"\b(20\d{2})\b"
)


def _is_outdated(text: str, threshold_years: int = 2) -> bool:
    """Check if the most recent year mentioned is older than threshold."""
    years = [int(y) for y in _DATE_PATTERN.findall(text)]
    if not years:
        return False
    current_year = datetime.now(timezone.utc).year
    return max(years) < current_year - threshold_years


class FactCheckAgent(BaseAgent):
    name = "fact_check_agent"
    rate_limiter = RateLimiter(rate=settings.factcheck_rate_limit)

    def __init__(self) -> None:
        super().__init__()
        self._llm = ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.gemini_api_key,
            temperature=0.1,   # Low temperature → more deterministic fact extraction
        )

    def _build_source_context(self, search_results: list[dict]) -> str:
        """Format search results into a context block for the LLM."""
        parts = []
        for i, r in enumerate(search_results[:20], 1):  # Cap at 20 sources
            content = r.get("content") or r.get("snippet", "")
            content = content[:1500]  # Truncate per source
            paywalled = " [PAYWALLED – snippet only]" if r.get("paywalled") else ""
            parts.append(
                f"--- SOURCE {i}{paywalled} ---\n"
                f"URL: {r.get('url', 'unknown')}\n"
                f"Title: {r.get('title', 'unknown')}\n"
                f"Date: {r.get('published_date', 'unknown')}\n"
                f"Content: {content}\n"
            )
        return "\n".join(parts)

    def _parse_claims(self, raw: str) -> list[dict]:
        """Parse LLM JSON output into claim dicts with validation."""
        # Strip markdown fencing
        if "```" in raw:
            raw = raw.split("```")[1]
            if raw.lower().startswith("json"):
                raw = raw[4:]

        try:
            claims = json.loads(raw.strip())
        except json.JSONDecodeError:
            # Try to extract JSON array with regex fallback
            match = re.search(r"\[.*\]", raw, re.DOTALL)
            if match:
                try:
                    claims = json.loads(match.group())
                except Exception:
                    self._log.error("fact_check.parse_failed", raw=raw[:200])
                    return []
            else:
                return []

        validated = []
        for c in claims:
            if not isinstance(c, dict) or "text" not in c:
                continue
            claim = {
                "text": str(c.get("text", "")),
                "sources": c.get("sources", []),
                "confidence": float(max(0.0, min(1.0, c.get("confidence", 0.5)))),
                "status": c.get("status", "unverified"),
                "flags": list(c.get("flags", [])),
                "conflict_note": str(c.get("conflict_note", "")),
            }
            # Post-process: flag if text mentions old dates
            if _is_outdated(claim["text"]):
                if "outdated" not in claim["flags"]:
                    claim["flags"].append("outdated")
                claim["confidence"] = min(claim["confidence"], 0.7)

            validated.append(claim)

        return validated

    def _run(self, state: ResearchState) -> dict[str, Any]:
        search_results = state.get("search_results", [])
        if not search_results:
            self._log.warning("fact_check.no_sources")
            return {"claims": [], "status": "fact_check_no_sources"}

        self._log.info("fact_check.start", sources=len(search_results))
        context = self._build_source_context(search_results)

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=f"Topic: {state['topic']}\n\nSources:\n{context}"
            ),
        ]

        response = self._llm.invoke(messages)
        claims = self._parse_claims(response.content)

        self._log.info(
            "fact_check.done",
            claims=len(claims),
            verified=sum(1 for c in claims if c["status"] == "verified"),
            disputed=sum(1 for c in claims if c["status"] == "disputed"),
        )

        return {
            "claims": claims,
            "status": "fact_check_complete",
        }
