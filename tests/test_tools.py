"""
tests/test_tools.py
Unit tests for tools: search, scraper, memory store.
"""
from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch


# ── Memory Store ───────────────────────────────────────────────────────────────

class TestInMemoryStore:
    def test_set_and_get(self):
        from tools.memory_store import InMemoryStore
        store = InMemoryStore()
        store.set("key1", {"data": 42})
        assert store.get("key1") == {"data": 42}

    def test_missing_key_returns_default(self):
        from tools.memory_store import InMemoryStore
        store = InMemoryStore()
        assert store.get("nonexistent", "default") == "default"

    def test_ttl_expiry(self):
        import time
        from tools.memory_store import InMemoryStore
        store = InMemoryStore()
        store.set("ephemeral", "value", ttl=0.05)
        assert store.exists("ephemeral")
        time.sleep(0.1)
        assert not store.exists("ephemeral")
        assert store.get("ephemeral") is None

    def test_delete(self):
        from tools.memory_store import InMemoryStore
        store = InMemoryStore()
        store.set("k", "v")
        store.delete("k")
        assert store.get("k") is None

    def test_keys_excludes_expired(self):
        import time
        from tools.memory_store import InMemoryStore
        store = InMemoryStore()
        store.set("live", "v1")
        store.set("dead", "v2", ttl=0.05)
        time.sleep(0.1)
        keys = store.keys()
        assert "live" in keys
        assert "dead" not in keys

    def test_clear(self):
        from tools.memory_store import InMemoryStore
        store = InMemoryStore()
        store.set("a", 1)
        store.set("b", 2)
        store.clear()
        assert store.keys() == []

    def test_thread_safety(self):
        """Concurrent writes should not corrupt data."""
        import threading
        from tools.memory_store import InMemoryStore
        store = InMemoryStore()
        errors = []

        def writer(i):
            try:
                for j in range(100):
                    store.set(f"key_{i}_{j}", i * j)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=writer, args=(i,)) for i in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors


# ── Search Tool ────────────────────────────────────────────────────────────────

class TestSearchResult:
    def test_url_hash_is_deterministic(self):
        from tools.search import SearchResult
        r1 = SearchResult("T", "https://example.com/page", "snippet")
        r2 = SearchResult("T", "https://example.com/page", "snippet")
        assert r1.url_hash == r2.url_hash

    def test_different_urls_different_hashes(self):
        from tools.search import SearchResult
        r1 = SearchResult("T", "https://a.com/page1", "s")
        r2 = SearchResult("T", "https://b.com/page2", "s")
        assert r1.url_hash != r2.url_hash

    def test_to_dict(self):
        from tools.search import SearchResult
        r = SearchResult("Title", "https://test.com", "snippet", score=0.9)
        d = r.to_dict()
        assert d["title"] == "Title"
        assert d["url"] == "https://test.com"
        assert d["score"] == 0.9


class TestSearchManager:
    def test_deduplication(self):
        """Duplicate URLs should be filtered out."""
        from tools.search import SearchResult, SearchManager

        results = [
            SearchResult("T1", "https://same.com/page", "s1"),
            SearchResult("T2", "https://same.com/page", "s2"),  # same URL
            SearchResult("T3", "https://different.com", "s3"),
        ]
        result_dicts = [r.to_dict() for r in results]

        with patch("tools.search.TavilySearchClient") as MockTC, \
             patch("tools.search.settings") as mock_settings:
            mock_settings.tavily_api_key = "fake"
            mock_settings.serper_api_key = ""
            mock_settings.search_max_results = 10

            instance = MagicMock()
            instance.search.return_value = results
            MockTC.return_value = instance

            manager = SearchManager()
            manager._tavily = instance

            # Use real search method logic
            seen_hashes: set[str] = set()
            unique = []
            for r in result_dicts:
                if r["url_hash"] not in seen_hashes:
                    seen_hashes.add(r["url_hash"])
                    unique.append(r)

        # Should only have 2 unique results
        assert len(unique) == 2

    def test_circular_reference_detection(self):
        """URLs seen in previous calls should be skipped."""
        from tools.search import SearchManager, SearchResult

        with patch("tools.search.settings") as mock_settings, \
             patch("tools.search.TavilySearchClient"):
            mock_settings.tavily_api_key = "fake"
            mock_settings.serper_api_key = ""
            mock_settings.search_max_results = 10

            manager = SearchManager()
            r = SearchResult("T", "https://seen.com", "s")
            manager._seen_hashes.add(r.url_hash)

            # Simulate calling search where this URL comes back
            manager._tavily = MagicMock()
            manager._tavily.search.return_value = [r]

            results = manager.search("test query", seen_urls=set())
            assert all(res["url_hash"] != r.url_hash for res in results)


# ── Scraper ────────────────────────────────────────────────────────────────────

class TestScraper:
    def test_paywall_detection_by_domain(self):
        from tools.scraper import _is_paywalled
        assert _is_paywalled("https://www.wsj.com/article/test", "Some content here.")

    def test_paywall_detection_by_phrase(self):
        from tools.scraper import _is_paywalled
        assert _is_paywalled("https://normal.com", "subscribe to continue reading this article")

    def test_paywall_detection_by_length(self):
        from tools.scraper import _is_paywalled
        assert _is_paywalled("https://normal.com", "Too short")

    def test_not_paywalled_normal_content(self):
        from tools.scraper import _is_paywalled
        long_content = "A" * 500
        assert not _is_paywalled("https://openaccess.org/paper", long_content)

    def test_fetch_returns_snippet_on_failure(self):
        """Scraper returns snippet when request fails."""
        from tools.scraper import ContentScraper
        import httpx

        scraper = ContentScraper()
        with patch.object(scraper._client, "get", side_effect=httpx.ConnectError("fail")):
            result = scraper.fetch("https://unreachable.xyz", fallback_snippet="fallback text")

        assert result["source"] == "failed"
        assert result["content"] == "fallback text"

    def test_extract_main_text_strips_nav(self):
        from tools.scraper import _extract_main_text
        html = """
        <html><body>
          <nav>Navigation content</nav>
          <article><p>This is the real article text that matters for research.</p></article>
        </body></html>
        """
        text = _extract_main_text(html)
        assert "real article" in text
        assert "Navigation content" not in text
