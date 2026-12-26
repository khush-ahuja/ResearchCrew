"""Tools the research agents can call: web search and page fetching.

Both are small classes behind simple interfaces so tests can swap in offline fakes.
"""
import os
import re
import time
from dataclasses import dataclass
from html import unescape
from typing import Protocol
from urllib.parse import quote

USER_AGENT = "Mozilla/5.0 (ResearchCrew; +https://github.com/khush-ahuja/ResearchCrew)"


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str


class Search(Protocol):
    def __call__(self, query: str, k: int = 5) -> list[SearchResult]: ...


class Fetch(Protocol):
    def __call__(self, url: str) -> str: ...


class DuckDuckGoSearch:
    """Web search with no API key (uses the `ddgs` package)."""

    def __call__(self, query: str, k: int = 5) -> list[SearchResult]:
        from ddgs import DDGS

        rows = DDGS().text(query, max_results=k) or []
        return [SearchResult(r.get("title", ""), r.get("href", ""), r.get("body", "")) for r in rows if r.get("href")]


class TavilySearch:
    """Optional: Tavily's search API (set TAVILY_API_KEY). Often cleaner results for research."""

    def __init__(self, api_key: str):
        self.api_key = api_key

    def __call__(self, query: str, k: int = 5) -> list[SearchResult]:
        import httpx

        r = httpx.post("https://api.tavily.com/search", timeout=30,
                       json={"api_key": self.api_key, "query": query, "max_results": k})
        r.raise_for_status()
        return [SearchResult(x["title"], x["url"], x.get("content", "")) for x in r.json().get("results", [])]


class WikipediaSearch:
    """Wikipedia's search API: no key, and it answers cloud IPs that DuckDuckGo often turns away.

    Narrow by design (one site), so it is a fallback, not the first choice.
    """

    def __call__(self, query: str, k: int = 5) -> list[SearchResult]:
        import httpx

        r = httpx.get("https://en.wikipedia.org/w/api.php", timeout=20, headers={"User-Agent": USER_AGENT},
                      params={"action": "query", "list": "search", "srsearch": query, "srlimit": k, "format": "json"})
        r.raise_for_status()
        rows = r.json().get("query", {}).get("search", [])
        return [SearchResult(x["title"], "https://en.wikipedia.org/wiki/" + quote(x["title"].replace(" ", "_")),
                             unescape(re.sub(r"<[^>]+>", "", x.get("snippet", "")))) for x in rows]


class FallbackSearch:
    """Tries each search engine in turn, retrying with exponential backoff before moving on.

    An empty result counts as a miss: a blocked DuckDuckGo request returns no rows, not an error.
    Raises only if every engine raised, so "nothing found" and "search is down" stay distinguishable.
    """

    def __init__(self, engines: list[Search], attempts: int = 2, base_delay: float = 1.0, sleep=time.sleep):
        self.engines, self.attempts, self.base_delay, self.sleep = engines, attempts, base_delay, sleep

    def __call__(self, query: str, k: int = 5) -> list[SearchResult]:
        errors, answered = [], False
        for engine in self.engines:
            for attempt in range(self.attempts):
                try:
                    results = engine(query, k=k)
                    answered = True
                    if results:
                        return results
                except Exception as e:
                    errors.append(f"{type(engine).__name__}: {e}")
                if attempt < self.attempts - 1:
                    self.sleep(self.base_delay * 2**attempt)
        if errors and not answered:
            raise RuntimeError("every search engine failed: " + "; ".join(errors))
        return []


def default_search() -> Search:
    """Tavily first if TAVILY_API_KEY is set, then DuckDuckGo, then Wikipedia."""
    key = os.getenv("TAVILY_API_KEY")
    return FallbackSearch(([TavilySearch(key)] if key else []) + [DuckDuckGoSearch(), WikipediaSearch()])


class HttpFetch:
    """Downloads a page and returns its readable text (scripts, nav and footers removed)."""

    def __init__(self, max_chars: int = 6000, timeout: float = 15.0):
        self.max_chars, self.timeout = max_chars, timeout

    def __call__(self, url: str) -> str:
        import httpx
        from bs4 import BeautifulSoup

        r = httpx.get(url, timeout=self.timeout, follow_redirects=True,
                      headers={"User-Agent": USER_AGENT})
        r.raise_for_status()
        if "html" not in r.headers.get("content-type", "html"):
            return r.text[: self.max_chars]
        soup = BeautifulSoup(r.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form", "noscript"]):
            tag.decompose()
        text = re.sub(r"\n\s*\n+", "\n\n", soup.get_text("\n"))
        return re.sub(r"[ \t]+", " ", text).strip()[: self.max_chars]
