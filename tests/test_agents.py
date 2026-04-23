"""
tests/test_agents.py
Unit tests for all 5 pipeline agents.
"""
from __future__ import annotations

import json
import pytest
from unittest.mock import MagicMock, patch


# ── Research Agent ─────────────────────────────────────────────────────────────

class TestResearchAgent:
    def test_run_returns_search_results(self, base_state, mock_search):
        """Research agent should populate search_results in state."""
        with patch("agents.research.search_manager", mock_search), \
             patch("agents.research.scraper") as mock_scraper, \
             patch("langchain_google_genai.ChatGoogleGenerativeAI") as MockLLM:

            mock_scraper.fetch.return_value = {
                "content": "Detailed content", "paywalled": False, "source": "scraped"
            }
            mock_llm_instance = MagicMock()
            mock_llm_instance.invoke.return_value = MagicMock(
                content='["AI trends 2024", "machine learning breakthroughs"]'
            )
            MockLLM.return_value = mock_llm_instance

            from agents.research import ResearchAgent
            agent = ResearchAgent()
            result = agent._run(base_state)

        assert "search_results" in result
        assert isinstance(result["search_results"], list)
        assert len(result["search_results"]) > 0

    def test_run_handles_empty_search(self, base_state):
        """Research agent should handle empty search results gracefully."""
        with patch("agents.research.search_manager") as mock_sm, \
             patch("agents.research.scraper"), \
             patch("langchain_google_genai.ChatGoogleGenerativeAI") as MockLLM:

            mock_sm.search.return_value = []
            mock_llm_instance = MagicMock()
            mock_llm_instance.invoke.return_value = MagicMock(content='["test query"]')
            MockLLM.return_value = mock_llm_instance

            from agents.research import ResearchAgent
            agent = ResearchAgent()
            result = agent._run(base_state)

        assert "search_results" in result
        assert result["search_results"] == []

    def test_generate_queries_fallback(self, base_state):
        """Query generation falls back gracefully on JSON parse failure."""
        with patch("langchain_google_genai.ChatGoogleGenerativeAI") as MockLLM:
            mock_llm_instance = MagicMock()
            mock_llm_instance.invoke.return_value = MagicMock(
                content="not valid json here"
            )
            MockLLM.return_value = mock_llm_instance

            from agents.research import ResearchAgent
            agent = ResearchAgent()
            queries = agent._generate_queries("AI trends")

        assert isinstance(queries, list)
        assert len(queries) >= 1

    def test_run_with_critique(self, base_state):
        """Research agent re-targets queries based on critic feedback."""
        base_state["critique"] = {
            "issues": ["Missing coverage of European AI regulations"],
            "recommendation": "revise",
        }
        with patch("agents.research.search_manager") as mock_sm, \
             patch("agents.research.scraper") as mock_scraper, \
             patch("langchain_google_genai.ChatGoogleGenerativeAI") as MockLLM:

            mock_sm.search.return_value = []
            mock_scraper.fetch.return_value = {"content": "", "paywalled": False, "source": "failed"}
            mock_llm_instance = MagicMock()
            mock_llm_instance.invoke.return_value = MagicMock(
                content='["EU AI Act 2024", "European AI regulation"]'
            )
            MockLLM.return_value = mock_llm_instance

            from agents.research import ResearchAgent
            agent = ResearchAgent()
            result = agent._run(base_state)

        # LLM should have been called once (with critique context)
        assert mock_llm_instance.invoke.called


# ── Fact-Check Agent ───────────────────────────────────────────────────────────

class TestFactCheckAgent:
    _valid_claims_json = json.dumps([
        {
            "text": "AI market grew 40% in 2024.",
            "sources": ["https://a.com", "https://b.com"],
            "confidence": 0.85,
            "status": "verified",
            "flags": [],
            "conflict_note": "",
        }
    ])

    def test_run_extracts_claims(self, state_with_results):
        """Fact-check agent should return claims list."""
        with patch("langchain_google_genai.ChatGoogleGenerativeAI") as MockLLM:
            mock_instance = MagicMock()
            mock_instance.invoke.return_value = MagicMock(content=self._valid_claims_json)
            MockLLM.return_value = mock_instance

            from agents.fact_check import FactCheckAgent
            agent = FactCheckAgent()
            result = agent._run(state_with_results)

        assert "claims" in result
        assert len(result["claims"]) == 1
        assert result["claims"][0]["confidence"] == pytest.approx(0.85, abs=0.01)

    def test_run_no_sources(self, base_state):
        """Fact-check with no sources should return empty claims list."""
        with patch("langchain_google_genai.ChatGoogleGenerativeAI") as MockLLM:
            MockLLM.return_value = MagicMock()
            from agents.fact_check import FactCheckAgent
            agent = FactCheckAgent()
            result = agent._run(base_state)

        assert result["claims"] == []

    def test_parse_claims_invalid_json(self, state_with_results):
        """Fact-check agent handles malformed LLM JSON output."""
        with patch("langchain_google_genai.ChatGoogleGenerativeAI") as MockLLM:
            mock_instance = MagicMock()
            mock_instance.invoke.return_value = MagicMock(content="sorry, I cannot help")
            MockLLM.return_value = mock_instance

            from agents.fact_check import FactCheckAgent
            agent = FactCheckAgent()
            result = agent._run(state_with_results)

        assert "claims" in result
        assert isinstance(result["claims"], list)

    def test_confidence_clamped(self, state_with_results):
        """Confidence scores are always clamped to [0.0, 1.0]."""
        bad_claims = json.dumps([{
            "text": "Test claim",
            "sources": [],
            "confidence": 1.5,  # Over 1
            "status": "unverified",
            "flags": [],
            "conflict_note": "",
        }])
        with patch("langchain_google_genai.ChatGoogleGenerativeAI") as MockLLM:
            mock_instance = MagicMock()
            mock_instance.invoke.return_value = MagicMock(content=bad_claims)
            MockLLM.return_value = mock_instance

            from agents.fact_check import FactCheckAgent
            agent = FactCheckAgent()
            result = agent._run(state_with_results)

        assert result["claims"][0]["confidence"] <= 1.0

    def test_outdated_flag(self, state_with_results):
        """Claims mentioning old years get 'outdated' flag."""
        old_claims = json.dumps([{
            "text": "AI was revolutionary in 2015.",
            "sources": ["https://a.com"],
            "confidence": 0.9,
            "status": "verified",
            "flags": [],
            "conflict_note": "",
        }])
        with patch("langchain_google_genai.ChatGoogleGenerativeAI") as MockLLM:
            mock_instance = MagicMock()
            mock_instance.invoke.return_value = MagicMock(content=old_claims)
            MockLLM.return_value = mock_instance

            from agents.fact_check import FactCheckAgent
            agent = FactCheckAgent()
            result = agent._run(state_with_results)

        claim = result["claims"][0]
        assert "outdated" in claim["flags"]
        assert claim["confidence"] <= 0.7


# ── Synthesis Agent ────────────────────────────────────────────────────────────

class TestSynthesisAgent:
    def test_run_generates_report(self, state_with_claims):
        """Synthesis agent produces a non-empty draft report."""
        mock_report = "# AI Trends 2024\n\nAI grew significantly. [confidence: 0.88]"
        with patch("langchain_google_genai.ChatGoogleGenerativeAI") as MockLLM:
            mock_instance = MagicMock()
            mock_instance.invoke.return_value = MagicMock(content=mock_report)
            MockLLM.return_value = mock_instance

            from agents.synthesis import SynthesisAgent
            agent = SynthesisAgent()
            result = agent._run(state_with_claims)

        assert "draft_report" in result
        assert len(result["draft_report"]) > 10
        assert "confidence" in result["draft_report"]

    def test_run_no_claims_fallback(self, base_state):
        """Synthesis with no claims returns a minimal fallback report."""
        with patch("langchain_google_genai.ChatGoogleGenerativeAI") as MockLLM:
            MockLLM.return_value = MagicMock()
            from agents.synthesis import SynthesisAgent
            agent = SynthesisAgent()
            result = agent._run(base_state)

        assert "draft_report" in result
        assert "No verified claims" in result["draft_report"]

    def test_run_adds_h1_if_missing(self, state_with_claims):
        """Synthesis agent adds H1 if LLM forgets to include it."""
        with patch("langchain_google_genai.ChatGoogleGenerativeAI") as MockLLM:
            mock_instance = MagicMock()
            mock_instance.invoke.return_value = MagicMock(
                content="No heading here, just content."
            )
            MockLLM.return_value = mock_instance

            from agents.synthesis import SynthesisAgent
            agent = SynthesisAgent()
            result = agent._run(state_with_claims)

        assert result["draft_report"].startswith("#")


# ── Critic Agent ───────────────────────────────────────────────────────────────

class TestCriticAgent:
    _valid_critique = json.dumps({
        "issues": ["Missing coverage of AI safety"],
        "severity": "medium",
        "recommendation": "revise",
        "summary": "The report lacks important safety considerations.",
    })

    _approve_critique = json.dumps({
        "issues": [],
        "severity": "low",
        "recommendation": "approve",
        "summary": "Report is comprehensive and well-sourced.",
    })

    def test_run_returns_critique(self, state_with_draft):
        """Critic agent returns well-formed critique dict."""
        with patch("langchain_google_genai.ChatGoogleGenerativeAI") as MockLLM:
            mock_instance = MagicMock()
            mock_instance.invoke.return_value = MagicMock(content=self._valid_critique)
            MockLLM.return_value = mock_instance

            from agents.critic import CriticAgent
            agent = CriticAgent()
            result = agent._run(state_with_draft)

        assert "critique" in result
        assert result["critique"]["recommendation"] in ["revise", "approve"]

    def test_run_increments_iteration(self, state_with_draft):
        """Critic agent increments iteration_count."""
        state_with_draft["iteration_count"] = 1
        with patch("langchain_google_genai.ChatGoogleGenerativeAI") as MockLLM:
            mock_instance = MagicMock()
            mock_instance.invoke.return_value = MagicMock(content=self._approve_critique)
            MockLLM.return_value = mock_instance

            from agents.critic import CriticAgent
            agent = CriticAgent()
            result = agent._run(state_with_draft)

        assert result["iteration_count"] == 2

    def test_run_no_draft_fallback(self, base_state):
        """Critic with no draft falls back gracefully."""
        with patch("langchain_google_genai.ChatGoogleGenerativeAI") as MockLLM:
            MockLLM.return_value = MagicMock()
            from agents.critic import CriticAgent
            agent = CriticAgent()
            result = agent._run(base_state)

        assert result["critique"]["recommendation"] == "approve"


# ── Formatter Agent ────────────────────────────────────────────────────────────

class TestFormatterAgent:
    def test_markdown_format(self, state_with_draft):
        """Formatter returns draft unchanged for markdown format."""
        from agents.formatter import FormatterAgent
        agent = FormatterAgent()
        result = agent._run(state_with_draft)

        assert "final_report" in result
        assert result["final_report"] == state_with_draft["draft_report"]
        assert result["final_report_bytes"] == state_with_draft["draft_report"].encode("utf-8")

    def test_html_format(self, state_with_draft):
        """Formatter produces HTML string with confidence badges."""
        state_with_draft["output_format"] = "html"
        from agents.formatter import FormatterAgent
        agent = FormatterAgent()
        result = agent._run(state_with_draft)

        assert "final_report" in result
        assert "<html" in result["final_report"].lower()
        assert "confidence-badge" in result["final_report"]

    def test_empty_draft_fallback(self, base_state):
        """Formatter returns error message when no draft provided."""
        from agents.formatter import FormatterAgent
        agent = FormatterAgent()
        result = agent._run(base_state)

        assert result["status"] == "formatter_failed"
        assert "Error" in result["final_report"]


# ── Base Agent ─────────────────────────────────────────────────────────────────

class TestBaseAgent:
    def test_retry_on_failure(self, base_state):
        """BaseAgent retries failed _run calls up to max_retries."""
        from agents.base import BaseAgent

        class BrokenAgent(BaseAgent):
            name = "broken"
            call_count = 0

            def _run(self, state):
                BrokenAgent.call_count += 1
                raise ValueError("Deliberate failure")

        BrokenAgent.max_retries = 2
        agent = BrokenAgent()
        result = agent.run(base_state)

        assert BrokenAgent.call_count == 2
        assert "errors" in result
        assert "broken" in result["errors"][0]

    def test_rate_limiter(self):
        """RateLimiter doesn't let more tokens than capacity through instantly."""
        import time
        from agents.base import RateLimiter

        limiter = RateLimiter(rate=100, capacity=2)
        start = time.monotonic()
        for _ in range(3):  # 3rd should block
            limiter.acquire()
        elapsed = time.monotonic() - start
        assert elapsed >= 0.001  # At least some waiting occurred
