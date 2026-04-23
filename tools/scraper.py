"""
tools/scraper.py
Lightweight content scraper with paywall detection and graceful fallback.
"""
from __future__ import annotations

import re
from typing import Optional
import structlog
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

log = structlog.get_logger(__name__)

# Domains known to heavily paywall content
PAYWALL_DOMAINS = {
    "wsj.com", "ft.com", "nytimes.com", "bloomberg.com",
    "economist.com", "hbr.org", "nature.com", "science.org",
    "thelancet.com", "nejm.org", "businessinsider.com",
    "washingtonpost.com", "thetimes.co.uk",
}

_PAYWALL_PHRASES = [
    "subscribe to continue",
    "subscription required",
    "members only",
    "sign in to read",
    "create a free account",
    "you've used all your free articles",
    "to continue reading",
    "unlimited access",
]

MIN_CONTENT_LENGTH = 300  # chars; below this → likely paywalled / error page


def _is_paywalled(url: str, text: str) -> bool:
    domain = re.sub(r"^https?://(www\.)?", "", url).split("/")[0]
    if any(pw in domain for pw in PAYWALL_DOMAINS):
        return True
    lower = text.lower()
    if any(phrase in lower for phrase in _PAYWALL_PHRASES):
        return True
    if len(text.strip()) < MIN_CONTENT_LENGTH:
        return True
    return False


def _extract_main_text(html: str) -> str:
    """Strip HTML tags and extract readable text."""
    from bs4 import BeautifulSoup  # type: ignore
    soup = BeautifulSoup(html, "lxml")

    # Remove boilerplate elements
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form"]):
        tag.decompose()

    # Try article body first, then fall back to body
    article = soup.find("article") or soup.find(attrs={"role": "main"}) or soup.body
    if not article:
        return soup.get_text(separator=" ", strip=True)[:4000]

    return article.get_text(separator=" ", strip=True)[:4000]


class ContentScraper:
    """Fetches page content, falling back to snippet on paywall detection."""

    def __init__(self) -> None:
        import httpx
        self._client = httpx.Client(
            timeout=15,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (compatible; ResearchBot/1.0; "
                    "+https://github.com/research-engine)"
                )
            },
            follow_redirects=True,
        )

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        retry=retry_if_exception_type(Exception),
        reraise=False,
    )
    def fetch(self, url: str, fallback_snippet: str = "") -> dict:
        """
        Fetch URL content.

        Returns:
            {
                "url": str,
                "content": str,
                "paywalled": bool,
                "source": "scraped" | "snippet" | "failed",
            }
        """
        log.debug("scraper.fetch", url=url)
        try:
            resp = self._client.get(url)
            resp.raise_for_status()
            text = _extract_main_text(resp.text)

            if _is_paywalled(url, text):
                log.info("scraper.paywalled", url=url)
                return {
                    "url": url,
                    "content": fallback_snippet,
                    "paywalled": True,
                    "source": "snippet",
                }

            log.info("scraper.ok", url=url, chars=len(text))
            return {
                "url": url,
                "content": text,
                "paywalled": False,
                "source": "scraped",
            }

        except Exception as e:
            log.warning("scraper.failed", url=url, error=str(e))
            return {
                "url": url,
                "content": fallback_snippet,
                "paywalled": False,
                "source": "failed",
            }

    def close(self) -> None:
        self._client.close()


# Module-level singleton
scraper = ContentScraper()
