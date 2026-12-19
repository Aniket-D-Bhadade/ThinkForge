"""Thin wrapper around the Olostep REST API (https://api.olostep.com/v1).

Endpoints used (from the official docs):
  POST /v1/scrapes  body: {"url_to_scrape": ..., "formats": ["markdown", "html"],
                           "wait_before_scraping": 1500, "actions": [...]}
  POST /v1/maps     body: {"url": ..., "search_query": ..., "top_n": ...}
Authentication: header "Authorization: Bearer <OLOSTEP_API_KEY>".
"""
import time
from typing import Any

import requests

import config


class OlostepError(Exception):
    """Raised with a clear, user-friendly message."""


def _find_text(data: Any, keys: tuple[str, ...]) -> str:
    """Search a nested response for the first non-empty string under any of `keys`."""
    if isinstance(data, dict):
        for k in keys:
            v = data.get(k)
            if isinstance(v, str) and v.strip():
                return v
        for v in data.values():
            found = _find_text(v, keys)
            if found:
                return found
    elif isinstance(data, list):
        for v in data:
            found = _find_text(v, keys)
            if found:
                return found
    return ""


def _extract_metadata(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        return {}
    result = data.get("result") if isinstance(data.get("result"), dict) else data
    meta = result.get("page_metadata") if isinstance(result.get("page_metadata"), dict) else {}
    return meta


class OlostepClient:
    def __init__(self, api_key: str | None = None, base_url: str | None = None, timeout: int | None = None):
        self.api_key = api_key or config.OLOSTEP_API_KEY
        self.base_url = (base_url or config.OLOSTEP_BASE_URL).rstrip("/")
        self.timeout = timeout or config.REQUEST_TIMEOUT
        if not self.api_key:
            raise OlostepError("OLOSTEP_API_KEY is missing. Add it to your .env file.")

    def _post(self, path: str, body: dict[str, Any], attempts: int = 2) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        last: OlostepError | None = None
        for i in range(attempts):
            try:
                resp = requests.post(f"{self.base_url}{path}", headers=headers, json=body, timeout=self.timeout)
            except requests.Timeout:
                last = OlostepError("Olostep timed out while loading the page.")
            except requests.ConnectionError:
                last = OlostepError("Network problem: could not reach Olostep. Check your internet connection.")
            else:
                if resp.status_code == 401:
                    raise OlostepError("Olostep rejected the API key. Check OLOSTEP_API_KEY in .env.")
                if resp.status_code == 403:
                    raise OlostepError(f"Website or Olostep blocked access (403): {resp.text[:160]}")
                if resp.status_code == 429:
                    last = OlostepError("Olostep rate limit reached. Wait a moment and try again.")
                elif resp.status_code >= 500:
                    last = OlostepError(f"Olostep server error ({resp.status_code}).")
                elif resp.status_code >= 400:
                    raise OlostepError(f"Olostep could not process this request ({resp.status_code}): {resp.text[:200]}")
                else:
                    try:
                        return resp.json()
                    except ValueError as exc:
                        raise OlostepError("Olostep returned an unreadable response.") from exc
            if i < attempts - 1:
                time.sleep(2 * (i + 1))
        raise last or OlostepError("Olostep request failed.")

    def scrape_rich(
        self,
        url: str,
        formats: tuple[str, ...] = ("markdown", "html"),
        wait_before_scraping: int | None = 1500,
        actions: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Fetch a page and return markdown, html, title, and HTTP status_code."""
        body: dict[str, Any] = {"url_to_scrape": url, "formats": list(formats)}
        if wait_before_scraping is not None and wait_before_scraping > 0:
            body["wait_before_scraping"] = int(wait_before_scraping)
        if actions:
            body["actions"] = actions
        data = self._post("/scrapes", body)
        markdown = _find_text(data, ("markdown_content", "markdown")) or _find_text(data, ("text_content", "content"))
        html_text = _find_text(data, ("html_content", "html"))
        meta = _extract_metadata(data)
        status_code = meta.get("status_code")
        if status_code in (401, 403):
            raise OlostepError(f"Target website blocked access (HTTP {status_code}) or requires login.")
        if not markdown and not html_text:
            raise OlostepError("Olostep returned no readable content for this page.")
        return {
            "markdown": markdown,
            "html": html_text,
            "title": str(meta.get("title") or ""),
            "status_code": status_code,
        }

    def scrape(
        self,
        url: str,
        formats: tuple[str, ...] = ("markdown",),
        wait_before_scraping: int | None = 1200,
        actions: list[dict[str, Any]] | None = None,
    ) -> str:
        """Fetch a page and return its readable content as markdown text."""
        rich = self.scrape_rich(url, formats=formats, wait_before_scraping=wait_before_scraping, actions=actions)
        if not rich["markdown"]:
            raise OlostepError("Olostep returned no readable content for this page.")
        return rich["markdown"]

    def discover_links(self, url: str, search_query: str, top_n: int = 8) -> list[str]:
        """Ask Olostep for the website's links most relevant to `search_query`."""
        data = self._post("/maps", {"url": url, "search_query": search_query, "top_n": top_n})
        urls = data.get("urls") if isinstance(data, dict) else None
        if urls is None and isinstance(data, dict):
            urls = (data.get("result") or {}).get("urls")
        out: list[str] = []
        for u in urls or []:
            if isinstance(u, dict):
                u = u.get("url") or u.get("link")
            if isinstance(u, str) and u.startswith("http"):
                out.append(u)
        return out
