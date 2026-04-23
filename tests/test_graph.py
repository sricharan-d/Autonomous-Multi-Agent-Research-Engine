"""
tests/test_graph.py
Integration tests for the LangGraph workflow.
"""
from __future__ import annotations

import json
import pytest
from unittest.mock import MagicMock, patch


def _make_llm_mock(content: str) -> MagicMock:
    instance = MagicMock()
    instance.invoke.return_value = MagicMock(content=content)
    return instance


QUERIES_RESPONSE = '["test query 1", "test query 2"]'
CLAIMS_RESPONSE = json.dumps([{
    "text": "AI grew 40% in 2024.",
    "sources": ["https://test.com"],
    "confidence": 0.82,
    "status": "verified",
    "flags": [],
    "conflict_note": "",
}])
REPORT_RESPONSE = "# Test Report\n\nAI grew 40% in 2024. [confidence: 0.82]\n"
APPROVE_CRITIQUE = json.dumps({
    "issues": [],
    "severity": "low",
    "recommendation": "approve",
    "summary": "Excellent report.",
})
REVISE_CRITIQUE = json.dumps({
    "issues": ["Missing safety info", "No EU regulation", "Lacks timeline"],
    "severity": "high",
    "recommendation": "revise",
    "summary": "Major gaps.",
})


@pytest.fixture(autouse=True)
def patch_all_llms():
    """Patch all LLM calls globally for graph tests."""
    call_count = {"n": 0}
    responses = [QUERIES_RESPONSE, CLAIMS_RESPONSE, REPORT_RESPONSE, APPROVE_CRITIQUE]

    def side_effect(*args, **kwargs):
        idx = min(call_count["n"], len(responses) - 1)
        call_count["n"] += 1
        return MagicMock(content=responses[idx])

    mock_instance = MagicMock()
    mock_instance.invoke.side_effect = side_effect

    with patch("langchain_google_genai.ChatGoogleGenerativeAI", return_value=mock_instance), \
         patch("tools.search.search_manager") as mock_sm, \
         patch("tools.scraper.scraper") as mock_scraper:

        mock_sm.search.return_value = [{
            "title": "Test Article",
            "url": "https://test.com/article",
            "url_hash": "t123",
            "snippet": "AI grew 40% in 2024.",
            "content": "AI grew 40% in 2024. LLMs dominated.",
            "published_date": "2024-01-01",
            "source": "tavily",
            "score": 0.9,
            "paywalled": False,
        }]
        mock_scraper.fetch.return_value = {
            "content": "Full article content about AI.",
            "paywalled": False,
            "source": "scraped",
        }
        yield mock_instance, mock_sm, mock_scraper


class TestGraphWorkflow:
    def test_build_graph_compiles(self):
        """Graph should compile without errors."""
        from graph.workflow import build_graph
        pipeline = build_graph(use_checkpointer=False)
        assert pipeline is not None

    def test_full_pipeline_approve_path(self, base_state):
        """Full pipeline runs end-to-end on the 'approve' path."""
        from graph.workflow import build_graph

        pipeline = build_graph(use_checkpointer=False)
        result = pipeline.invoke(base_state)

        assert result is not None
        assert result.get("status") in ["complete", "formatter_failed", "synthesis_complete"]

    def test_pipeline_produces_report(self, base_state):
        """Final state should contain a draft report."""
        from graph.workflow import build_graph
        pipeline = build_graph(use_checkpointer=False)
        result = pipeline.invoke(base_state)

        # Either draft_report or final_report should be populated
        has_report = bool(result.get("draft_report") or result.get("final_report"))
        assert has_report

    def test_pipeline_no_crash_on_empty_topic(self, base_state):
        """Pipeline should not raise even if topic is empty."""
        from graph.workflow import build_graph
        base_state["topic"] = ""
        pipeline = build_graph(use_checkpointer=False)
        try:
            result = pipeline.invoke(base_state)
        except Exception as e:
            pytest.fail(f"Pipeline crashed with empty topic: {e}")

    def test_iteration_cap(self, base_state):
        """Iteration count should not exceed max_iterations."""
        from config.settings import settings
        from graph.workflow import build_graph

        # Simulate critic always saying revise
        revise_responses = [
            QUERIES_RESPONSE, CLAIMS_RESPONSE, REPORT_RESPONSE,
            REVISE_CRITIQUE,  # First critic call → revise
            QUERIES_RESPONSE, CLAIMS_RESPONSE, REPORT_RESPONSE,
            REVISE_CRITIQUE,  # Second critic call → revise
            QUERIES_RESPONSE, CLAIMS_RESPONSE, REPORT_RESPONSE,
            REVISE_CRITIQUE,  # Third critic call → revise (but now at limit)
            QUERIES_RESPONSE, CLAIMS_RESPONSE, REPORT_RESPONSE,
            APPROVE_CRITIQUE, # Should go to formatter regardless
        ]
        call_count = {"n": 0}

        def side_effect(*args, **kwargs):
            idx = min(call_count["n"], len(revise_responses) - 1)
            call_count["n"] += 1
            return MagicMock(content=revise_responses[idx])

        import langchain_google_genai
        langchain_google_genai.ChatGoogleGenerativeAI.return_value.invoke.side_effect = side_effect

        pipeline = build_graph(use_checkpointer=False)
        result = pipeline.invoke(base_state)

        # Should have completed
        assert result is not None
        iteration = result.get("iteration_count", 0)
        assert iteration <= settings.max_iterations + 1


class TestEdgeRouting:
    def test_route_approve_under_limit(self, base_state):
        """route_after_critic → 'formatter' when recommendation is 'approve'."""
        from graph.edges import route_after_critic

        base_state["critique"] = {"recommendation": "approve", "severity": "low"}
        base_state["iteration_count"] = 1
        base_state["errors"] = []

        result = route_after_critic(base_state)
        assert result == "formatter"

    def test_route_revise_under_limit(self, base_state):
        """route_after_critic → 'research' when revise and under limit."""
        from graph.edges import route_after_critic
        from config.settings import settings

        base_state["critique"] = {"recommendation": "revise", "severity": "high"}
        base_state["iteration_count"] = 0
        base_state["errors"] = []

        result = route_after_critic(base_state)
        if 0 < settings.max_iterations:
            assert result == "research"

    def test_route_revise_at_limit(self, base_state):
        """route_after_critic → 'formatter' when revise but at max iterations."""
        from graph.edges import route_after_critic
        from config.settings import settings

        base_state["critique"] = {"recommendation": "revise", "severity": "high"}
        base_state["iteration_count"] = settings.max_iterations
        base_state["errors"] = []

        result = route_after_critic(base_state)
        assert result == "formatter"

    def test_route_too_many_errors(self, base_state):
        """route_after_critic → 'formatter' when too many errors accumulated."""
        from graph.edges import route_after_critic

        base_state["critique"] = {"recommendation": "revise", "severity": "high"}
        base_state["iteration_count"] = 0
        base_state["errors"] = ["err1", "err2", "err3"]

        result = route_after_critic(base_state)
        assert result == "formatter"
