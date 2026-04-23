"""
tests/conftest.py
Shared pytest fixtures and configuration.
"""
from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch


# ── State fixtures ─────────────────────────────────────────────────────────────

@pytest.fixture
def base_state():
    """Minimal valid pipeline state for testing."""
    return {
        "topic": "Artificial Intelligence trends 2024",
        "output_format": "markdown",
        "search_results": [],
        "seen_url_hashes": [],
        "claims": [],
        "confidence_scores": {},
        "draft_report": "",
        "critique": {},
        "final_report": "",
        "final_report_bytes": b"",
        "iteration_count": 0,
        "errors": [],
        "agent_logs": [],
        "status": "running",
    }


@pytest.fixture
def state_with_results(base_state):
    """State with realistic search results."""
    base_state["search_results"] = [
        {
            "title": "AI Trends 2024: A Comprehensive Overview",
            "url": "https://example-ai-news.com/trends-2024",
            "url_hash": "abc123",
            "snippet": "Artificial intelligence saw massive growth in 2024 with LLMs leading the way.",
            "content": (
                "Large language models dominated AI in 2024. GPT-4 and Gemini were widely adopted. "
                "The AI market grew by 40% year-over-year. Regulatory frameworks emerged in Europe and the US."
            ),
            "published_date": "2024-03-15",
            "source": "tavily",
            "score": 0.92,
            "paywalled": False,
        },
        {
            "title": "The State of AI Research — Nature",
            "url": "https://nature.com/ai-research-2024",
            "url_hash": "def456",
            "snippet": "Academic AI research published a record 150,000 papers in 2024.",
            "content": (
                "2024 saw record publication rates in AI/ML research. "
                "Key breakthroughs included multimodal models and reasoning capabilities. "
                "AI safety research also expanded significantly."
            ),
            "published_date": "2024-06-01",
            "source": "tavily",
            "score": 0.88,
            "paywalled": True,
        },
    ]
    return base_state


@pytest.fixture
def state_with_claims(state_with_results):
    """State with verified claims from fact-check."""
    state_with_results["claims"] = [
        {
            "text": "Large language models dominated the AI landscape in 2024.",
            "sources": ["https://example-ai-news.com/trends-2024"],
            "confidence": 0.88,
            "status": "verified",
            "flags": [],
            "conflict_note": "",
        },
        {
            "text": "The global AI market grew by approximately 40% year-over-year.",
            "sources": [
                "https://example-ai-news.com/trends-2024",
                "https://nature.com/ai-research-2024",
            ],
            "confidence": 0.75,
            "status": "verified",
            "flags": [],
            "conflict_note": "",
        },
        {
            "text": "Some sources claim AI caused 50% job losses in tech.",
            "sources": ["https://some-blog.com/ai-jobs"],
            "confidence": 0.25,
            "status": "disputed",
            "flags": ["single_source"],
            "conflict_note": "Multiple authoritative sources contradict this figure.",
        },
    ]
    return state_with_results


@pytest.fixture
def state_with_draft(state_with_claims):
    """State with a synthesized report draft."""
    state_with_claims["draft_report"] = """# Research Report: Artificial Intelligence trends 2024

## Executive Summary

Artificial intelligence experienced unprecedented growth in 2024. [confidence: 0.88]
The global AI market grew by approximately 40% year-over-year. [confidence: 0.75]

## Key Findings

Large language models dominated the AI landscape in 2024. [confidence: 0.88]

## Controversies

⚠️ **Disputed:** Some sources claim AI caused 50% job losses in tech. [confidence: 0.25]

## References

[1] AI Trends 2024 — https://example-ai-news.com/trends-2024
"""
    return state_with_claims


# ── LLM mock ──────────────────────────────────────────────────────────────────

@pytest.fixture
def mock_llm_response():
    """Create a mock LLM response object."""
    def _factory(content: str):
        mock = MagicMock()
        mock.content = content
        return mock
    return _factory


@pytest.fixture
def mock_gemini(mock_llm_response):
    """Patch ChatGoogleGenerativeAI to avoid real API calls."""
    with patch("langchain_google_genai.ChatGoogleGenerativeAI") as MockLLM:
        instance = MagicMock()
        MockLLM.return_value = instance
        yield instance, mock_llm_response


# ── Search mock ───────────────────────────────────────────────────────────────

@pytest.fixture
def mock_search():
    """Patch search_manager to return deterministic results."""
    mock_results = [
        {
            "title": "Test Article",
            "url": "https://test.com/article",
            "url_hash": "test123",
            "snippet": "Test content about AI.",
            "content": "Detailed test content about artificial intelligence trends.",
            "published_date": "2024-01-01",
            "source": "tavily",
            "score": 0.9,
            "paywalled": False,
        }
    ]
    with patch("tools.search.search_manager") as mock_sm:
        mock_sm.search.return_value = mock_results
        yield mock_sm
