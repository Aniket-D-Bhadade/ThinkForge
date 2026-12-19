"""Local Playwright scraper using FlowWork's persistent logged-in browser profile,
plus generic login-wall detection.
"""
import re
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import config
from execution.olostep_client import OlostepError
from observation.browser_observer import ensure_profile_dir, is_profile_locked_error, launch_persistent_browser
from utils.helpers import is_valid_url

LOGIN_URL_PARTS = ("/login", "/signin", "/sign-in", "/authwall", "/uas/login", "accounts.google.com")
LOGIN_PHRASES = (
    "sign in to continue",
    "log in to continue",
    "login to continue",
    "please log in",
    "sign in to view",
    "create an account to view",
    "you need to sign in",
    "join now to see",
)


def detect_login_wall(url: str, markdown: str = "", html: str = "", final_url: str = "") -> bool:
    """Return True when the fetched page looks like a login/authentication gate."""
    orig_low = (url or "").lower()
    fin_low = (final_url or url or "").lower()
    if any(p in fin_low for p in LOGIN_URL_PARTS) and not any(p in orig_low for p in LOGIN_URL_PARTS):
        return True

    md_low = (markdown or "").lower()
    if any(phrase in md_low for phrase in LOGIN_PHRASES) and len(md_low.strip()) < 3000:
        return True

    has_pw_input = bool(re.search(r'<input[^>]+type=["\']?password["\']?', html or "", re.IGNORECASE))
    if has_pw_input and len((markdown or "").strip()) < 1200:
        return True
    return False


class LocalBrowserClient:
    """Scrapes pages using the user's persistent logged-in Chrome/Chromium profile."""

    def __init__(self, profile_dir: Path | str | None = None, playwright_factory: Any = None, headless: bool = False):
        self.profile_dir = ensure_profile_dir(profile_dir)
        self.playwright_factory = playwright_factory
        self.headless = headless

    def _get_pw(self) -> Any:
        if self.playwright_factory is not None:
            return self.playwright_factory
        from playwright.sync_api import sync_playwright
        return sync_playwright

    def scrape_rich(
        self,
        url: str,
        formats: tuple[str, ...] = ("markdown", "html"),
        wait_before_scraping: int | None = 1500,
        actions: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        pw_factory = self._get_pw()
        try:
            with pw_factory() as p:
                context = launch_persistent_browser(p, self.profile_dir, headless=self.headless)
                try:
                    page = context.new_page()
                    page.goto(url, timeout=30000, wait_until="domcontentloaded")
                    if wait_before_scraping:
                        page.wait_for_timeout(int(wait_before_scraping))
                    final_url = page.url
                    title = page.title()
                    markdown = page.inner_text("body", timeout=5000)
                    html_text = page.content()
                finally:
                    context.close()
        except Exception as exc:
            if is_profile_locked_error(exc):
                raise OlostepError(
                    "This FlowWork browser profile is already in use. "
                    "Please close the other FlowWork browser window and try again."
                ) from exc
            raise OlostepError(f"Local browser could not load {url}: {exc}") from exc

        if detect_login_wall(url, markdown, html_text, final_url=final_url):
            raise OlostepError(f"Login required on {url}. Log in via Settings -> Open browser to log in, then retry.")

        return {
            "markdown": markdown,
            "html": html_text,
            "title": title,
            "status_code": 200,
            "final_url": final_url,
        }

    def scrape(self, url: str, **kwargs: Any) -> str:
        return self.scrape_rich(url, **kwargs)["markdown"]

    def discover_links(self, url: str, search_query: str, top_n: int = 8) -> list[str]:
        rich = self.scrape_rich(url, wait_before_scraping=1000)
        hrefs = re.findall(r'href=["\']([^"\']+)["\']', rich.get("html", ""), re.IGNORECASE)
        tokens = [t.lower() for t in re.split(r"\W+", search_query or "") if len(t) >= 3]
        base_host = urlparse(url).netloc.lower()
        scored: list[tuple[int, str]] = []
        seen: set[str] = set()
        for h in hrefs:
            full = urljoin(url, h)
            if not is_valid_url(full) or full in seen:
                continue
            if urlparse(full).netloc.lower() != base_host:
                continue
            seen.add(full)
            score = sum(1 for t in tokens if t in full.lower())
            if score > 0:
                scored.append((score, full))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [u for _, u in scored[:top_n]]
