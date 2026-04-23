"""
agents/critic.py
Critic Agent — reviews the draft report for gaps, bias, and logical errors.
"""
from __future__ import annotations

import json
import re
from typing import Any

import structlog
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

from agents.base import BaseAgent
from config.settings import settings
from graph.state import ResearchState

log = structlog.get_logger(__name__)

SYSTEM_PROMPT = """You are a rigorous peer reviewer and editorial critic. Your job is to
evaluate a research report draft for quality issues. Be thorough but fair.

Evaluate the report across these dimensions:

1. **Completeness**: Are there obvious gaps in the research? Missing perspectives?
2. **Bias**: Is the reporting balanced? Does it unfairly favour one viewpoint?
3. **Logical Consistency**: Are there internal contradictions or unsupported leaps?
4. **Source Quality**: Are claims backed by credible sources?
5. **Factual Accuracy**: Note any claims that seem questionable or contradicted by evidence.
6. **Coverage**: Given the topic, are there important sub-topics not addressed?

Return ONLY a valid JSON object with this exact structure:
{
  "issues": [
    "Issue description 1",
    "Issue description 2"
  ],
  "severity": "low" | "medium" | "high",
  "recommendation": "approve" | "revise",
  "summary": "One paragraph summary of the critique"
}

Decision rules:
- "approve" if: severity is "low" OR there are 0-2 minor issues
- "revise" if: severity is "medium" or "high" AND there are 3+ significant issues

Be actionable: each issue must clearly state WHAT is missing or wrong and WHY it matters.
"""


class CriticAgent(BaseAgent):
    name = "critic_agent"

    def __init__(self) -> None:
        super().__init__()
        self._llm = ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.gemini_api_key,
            temperature=0.2,
        )

    def _parse_critique(self, raw: str) -> dict:
        """Parse critic JSON output."""
        if "```" in raw:
            raw = raw.split("```")[1]
            if raw.lower().startswith("json"):
                raw = raw[4:]

        try:
            critique = json.loads(raw.strip())
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                try:
                    critique = json.loads(match.group())
                except Exception:
                    return self._fallback_critique("Parse failed")
            else:
                return self._fallback_critique("No JSON found")

        # Normalise
        return {
            "issues": list(critique.get("issues", [])),
            "severity": critique.get("severity", "low"),
            "recommendation": critique.get("recommendation", "approve"),
            "summary": str(critique.get("summary", "")),
        }

    def _fallback_critique(self, reason: str) -> dict:
        return {
            "issues": [reason],
            "severity": "low",
            "recommendation": "approve",
            "summary": f"Critique could not be parsed: {reason}. Approving by default.",
        }

    def _run(self, state: ResearchState) -> dict[str, Any]:
        draft = state.get("draft_report", "")
        topic = state["topic"]
        iteration = state.get("iteration_count", 0)

        if not draft:
            self._log.warning("critic.no_draft")
            return {
                "critique": self._fallback_critique("No draft provided"),
                "status": "critic_complete",
            }

        self._log.info("critic.start", iteration=iteration, draft_chars=len(draft))

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Topic: {topic}\n"
                    f"Review iteration: {iteration + 1}\n\n"
                    f"--- DRAFT REPORT ---\n{draft}"
                )
            ),
        ]

        response = self._llm.invoke(messages)
        critique = self._parse_critique(response.content)

        self._log.info(
            "critic.done",
            severity=critique["severity"],
            recommendation=critique["recommendation"],
            issues=len(critique["issues"]),
        )

        return {
            "critique": critique,
            "iteration_count": iteration + 1,
            "status": "critic_complete",
        }
