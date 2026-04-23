"""
tools/search.py
Tavily search wrapper with Serper.dev fallback, deduplication,
and circular-reference protection.
"""
from __future__ import annotations

import hashlib
from typing import Any
import structlog
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from config.settings import settings

log = structlog.get_logger(__name__)


def _make_url_hash(url: str) -> str:
    return hashlib.md5(url.encode()).hexdigest()[:12]


class SearchResult:
    """Normalised result for both Tavily and Serper responses."""

    def __init__(
        self,
        title: str,
        url: str,
        snippet: str,
        content: str = "",
        published_date: str = "",
        source: str = "unknown",
        score: float = 0.0,
    ):
        self.title = title
        self.url = url
        self.url_hash = _make_url_hash(url)
        self.snippet = snippet
        self.content = content
        self.published_date = published_date
        self.source = source
        self.score = score

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "url": self.url,
            "url_hash": self.url_hash,
            "snippet": self.snippet,
            "content": self.content,
            "published_date": self.published_date,
            "source": self.source,
            "score": self.score,
        }


class TavilySearchClient:
    """Primary search client using Tavily API."""

    def __init__(self) -> None:
        from tavily import TavilyClient  # type: ignore
        self._client = TavilyClient(api_key=settings.tavily_api_key)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    def search(self, query: str, max_results: int = 8) -> list[SearchResult]:
        log.info("tavily.search", query=query, max_results=max_results)
        response = self._client.search(
            query=query,
            max_results=max_results,
            include_raw_content=True,
            search_depth="advanced",
        )
        results = []
        for r in response.get("results", []):
            results.append(SearchResult(
                title=r.get("title", ""),
                url=r.get("url", ""),
                snippet=r.get("content", ""),
                content=r.get("raw_content", "") or r.get("content", ""),
                published_date=r.get("published_date", ""),
                source="tavily",
                score=r.get("score", 0.0),
            ))
        return results


class SerperSearchClient:
    """Fallback search client using Serper.dev."""

    def __init__(self) -> None:
        import httpx
        self._client = httpx.Client(timeout=15)
        self._api_key = settings.serper_api_key

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    def search(self, query: str, max_results: int = 8) -> list[SearchResult]:
        log.info("serper.search", query=query)
        resp = self._client.post(
            "https://google.serper.dev/search",
            headers={"X-API-KEY": self._api_key, "Content-Type": "application/json"},
            json={"q": query, "num": max_results},
        )
        resp.raise_for_status()
        data = resp.json()
        results = []
        for r in data.get("organic", []):
            results.append(SearchResult(
                title=r.get("title", ""),
                url=r.get("link", ""),
                snippet=r.get("snippet", ""),
                source="serper",
                score=0.5,
            ))
        return results


class SearchManager:
    """
    Orchestrates Tavily (primary) + Serper (fallback).
    Deduplicates URLs and detects circular references across calls.
    """

    def __init__(self) -> None:
        self._tavily: TavilySearchClient | None = None
        self._serper: SerperSearchClient | None = None
        self._seen_hashes: set[str] = set()

        if settings.tavily_api_key:
            try:
                self._tavily = TavilySearchClient()
            except Exception as e:
                log.warning("tavily.init_failed", error=str(e))

        if settings.serper_api_key:
            try:
                self._serper = SerperSearchClient()
            except Exception as e:
                log.warning("serper.init_failed", error=str(e))

    def search(
        self,
        query: str,
        max_results: int | None = None,
        seen_urls: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Execute a search, deduplicate results, and filter circular references.

        Args:
            query: Search query string
            max_results: Max result count (defaults to settings)
            seen_urls: Set of URL hashes already encountered in this pipeline run

        Returns:
            List of result dicts
        """
        n = max_results or settings.search_max_results
        results: list[SearchResult] = []

        # Try Tavily first
        if self._tavily:
            try:
                results = self._tavily.search(query, max_results=n)
                log.info("search.tavily_ok", count=len(results))
            except Exception as e:
                log.warning("search.tavily_failed", error=str(e))

        # Fallback to Serper
        if not results and self._serper:
            try:
                results = self._serper.search(query, max_results=n)
                log.info("search.serper_ok", count=len(results))
            except Exception as e:
                log.error("search.all_failed", error=str(e))
                return []

        # Deduplication + circular reference detection
        combined_seen = (seen_urls or set()) | self._seen_hashes
        unique: list[dict[str, Any]] = []
        for r in results:
            if r.url_hash in combined_seen:
                log.debug("search.dup_skipped", url=r.url)
                continue
            combined_seen.add(r.url_hash)
            self._seen_hashes.add(r.url_hash)
            unique.append(r.to_dict())

        log.info("search.complete", query=query, unique=len(unique))
        return unique

    def reset_seen(self) -> None:
        """Call between full pipeline runs."""
        self._seen_hashes.clear()


# Module-level singleton
search_manager = SearchManager()
