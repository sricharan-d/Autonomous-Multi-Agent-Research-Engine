"""
agents/synthesis.py
Synthesis Agent — builds a structured markdown report from verified claims.
"""
from __future__ import annotations

from typing import Any

import structlog
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

from agents.base import BaseAgent
from config.settings import settings
from graph.state import ResearchState

log = structlog.get_logger(__name__)

SYSTEM_PROMPT = """You are an expert academic writer and research synthesizer. Your job is to
write a comprehensive, well-structured research report in Markdown.

## Report Structure
Write a complete report with these sections:
1. **Executive Summary** (2-3 paragraphs)
2. **Background & Context**
3. **Key Findings** (organised by theme)
4. **Analysis & Implications**
5. **Controversies & Limitations** (if any disputed claims exist)
6. **Conclusion**
7. **References** (numbered citation list)

## Confidence Badge Rules
CRITICAL: After EVERY factual claim or statement, you MUST include an inline confidence badge:
`[confidence: X.XX]`

The confidence value must exactly match the score from the fact-checked claims provided.
For synthesized statements combining multiple claims, use the minimum confidence of the constituent claims.

## Quality Standards
- Write in clear, professional academic English
- Use inline citations like [1], [2] matched to the References section
- Mark disputed claims: ⚠️ **Disputed:** [claim] `[confidence: X.XX]`
- Mark outdated information: 📅 **Note (potentially outdated):** [claim]
- Do NOT invent facts not present in the provided claims
- Be comprehensive but concise — aim for 800-1500 words
"""


def _format_claims(claims: list[dict]) -> str:
    """Format claims as structured JSON for the LLM."""
    import json
    return json.dumps(claims, indent=2)


def _format_sources(search_results: list[dict]) -> str:
    """Build a references block with numbered citations."""
    seen = set()
    refs = []
    idx = 1
    for r in search_results:
        url = r.get("url", "")
        if url and url not in seen:
            seen.add(url)
            date_str = f" ({r['published_date']})" if r.get("published_date") else ""
            refs.append(f"[{idx}] {r.get('title', url)}{date_str}\n    {url}")
            idx += 1
    return "\n".join(refs)


class SynthesisAgent(BaseAgent):
    name = "synthesis_agent"

    def __init__(self) -> None:
        super().__init__()
        self._llm = ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.gemini_api_key,
            temperature=0.4,
        )

    def _run(self, state: ResearchState) -> dict[str, Any]:
        claims = state.get("claims", [])
        search_results = state.get("search_results", [])
        topic = state["topic"]

        self._log.info("synthesis.start", claims=len(claims), sources=len(search_results))

        if not claims:
            self._log.warning("synthesis.no_claims")
            draft = f"# Research Report: {topic}\n\n*No verified claims could be extracted.*"
            return {"draft_report": draft, "status": "synthesis_complete"}

        claims_json = _format_claims(claims)
        refs = _format_sources(search_results)

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"# Topic: {topic}\n\n"
                    f"## Verified Claims (with confidence scores)\n```json\n{claims_json}\n```\n\n"
                    f"## Available References\n{refs}"
                )
            ),
        ]

        response = self._llm.invoke(messages)
        draft = response.content.strip()

        # Ensure it starts with an H1
        if not draft.startswith("#"):
            draft = f"# Research Report: {topic}\n\n{draft}"

        self._log.info("synthesis.done", chars=len(draft))
        return {"draft_report": draft, "status": "synthesis_complete"}
