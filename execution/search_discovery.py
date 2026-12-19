"""Generic search URL discovery and pagination helpers (no site-specific hardcoding)."""
import re
from html.parser import HTMLParser
from typing import Any
from urllib.parse import quote_plus, urlencode, urljoin, urlparse

from utils.helpers import clip, is_valid_url

QUERY_FIELD_HINTS = ("q", "query", "search", "keyword", "keywords", "k", "role", "title", "what", "term", "s")
LOC_FIELD_HINTS = ("l", "loc", "location", "city", "where", "place", "region")
COMMON_SEARCH_PATHS = (
    "/jobs?q={query}",
    "/jobs?search={query}",
    "/search?q={query}",
)


def _domain_of(url: str) -> str:
    host = urlparse(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


def fill_url_template(template: str, query: str, location: str = "") -> str:
    """Fill `{query}` and `{location}` placeholders with URL-encoded values."""
    q_enc = quote_plus(query.strip())
    loc_clean = "" if location.strip().lower() in ("", "any", "any location") else location.strip()
    l_enc = quote_plus(loc_clean)
    url = template.replace("{query}", q_enc).replace("{location}", l_enc)
    # Remove empty location params like &location= or &l=
    if not l_enc:
        url = re.sub(r"([?&])(l|loc|location|where|city)=(?=&|$)", r"\1", url).rstrip("?&").replace("?&", "?")
    return url


class _FormAndLinkParser(HTMLParser):
    """Extracts GET/search <form> definitions, OpenSearch links, and pagination links."""

    def __init__(self) -> None:
        super().__init__()
        self.forms: list[dict[str, Any]] = []
        self.opensearch_hrefs: list[str] = []
        self.links: list[tuple[str, str]] = []
        self._cur_form: dict[str, Any] | None = None
        self._cur_link_href: str | None = None
        self._cur_link_text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        d = {k.lower(): (v or "") for k, v in attrs}
        t = tag.lower()
        if t == "link" and "opensearchdescription" in d.get("type", "").lower() and d.get("href"):
            self.opensearch_hrefs.append(d["href"])
        elif t == "form":
            self._cur_form = {
                "action": d.get("action", ""),
                "method": (d.get("method") or "get").lower(),
                "role": d.get("role", "").lower(),
                "inputs": [],
            }
        elif t == "input" and self._cur_form is not None:
            self._cur_form["inputs"].append({
                "name": d.get("name", ""),
                "type": (d.get("type") or "text").lower(),
                "placeholder": d.get("placeholder", "").lower(),
                "value": d.get("value", ""),
            })
        elif t == "a" and d.get("href"):
            self._cur_link_href = d["href"]
            self._cur_link_text = []

    def handle_data(self, data: str) -> None:
        if self._cur_link_href is not None:
            self._cur_link_text.append(data)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "form" and self._cur_form is not None:
            self.forms.append(self._cur_form)
            self._cur_form = None
        elif t == "a" and self._cur_link_href is not None:
            self.links.append((self._cur_link_href, clip("".join(self._cur_link_text), 80)))
            self._cur_link_href = None
            self._cur_link_text = []


def discover_search_url_from_html(html_text: str, base_url: str, query: str, location: str = "") -> str | None:
    """Inspect <form> elements in HTML to construct a GET search URL."""
    if not html_text:
        return None
    parser = _FormAndLinkParser()
    try:
        parser.feed(html_text)
    except Exception:
        return None

    loc_clean = "" if location.strip().lower() in ("", "any", "any location") else location.strip()
    for form in parser.forms:
        if form["method"] != "get" and form["role"] != "search":
            continue
        q_param, l_param, hidden = None, None, {}
        for inp in form["inputs"]:
            name = inp["name"]
            if not name:
                continue
            low = (name + " " + inp["placeholder"]).lower()
            if inp["type"] == "hidden":
                hidden[name] = inp["value"]
            elif not q_param and (inp["type"] == "search" or any(h == name.lower() or h in low for h in QUERY_FIELD_HINTS)):
                q_param = name
            elif not l_param and any(h == name.lower() or h in low for h in LOC_FIELD_HINTS):
                l_param = name
        if q_param:
            params = dict(hidden)
            params[q_param] = query.strip()
            if l_param and loc_clean:
                params[l_param] = loc_clean
            action_url = urljoin(base_url, form["action"] or urlparse(base_url).path or "/")
            sep = "&" if "?" in action_url else "?"
            return f"{action_url}{sep}{urlencode(params)}"
    return None


def find_next_page_url(html_text: str, current_url: str, page_num: int = 2) -> str | None:
    """Find a 'Next' or numbered pagination link in HTML."""
    if not html_text:
        return None
    parser = _FormAndLinkParser()
    try:
        parser.feed(html_text)
    except Exception:
        return None
    cur_norm = current_url.rstrip("/")
    for href, text in parser.links:
        low = text.lower().strip()
        if low in ("next", "next >", "›", "»", "load more", str(page_num)) or "next page" in low:
            cand = urljoin(current_url, href)
            if is_valid_url(cand) and cand.rstrip("/") != cur_norm and _domain_of(cand) == _domain_of(current_url):
                return cand
    return None


def propose_search_url_with_llm(llm: Any, base_url: str, html_text: str, markdown: str, query: str, location: str = "") -> str | None:
    """Ask Gemini to infer a search URL from the homepage HTML/links."""
    links_sample = []
    if html_text:
        p = _FormAndLinkParser()
        try:
            p.feed(html_text)
            links_sample = [f"{t} -> {urljoin(base_url, h)}" for h, t in p.links[:35] if h]
        except Exception:
            pass
    prompt = (
        f"Website: {base_url}\n"
        f"Desired keyword/role: {query}\n"
        f"Desired location: {location or 'Any'}\n\n"
        f"Links found on page:\n" + "\n".join(links_sample[:30]) + "\n\n"
        f"Page snippet:\n{clip(markdown or '', 2500)}\n\n"
        "Propose the most likely direct search results URL on this domain for the keyword (and location if supported). "
        'Return JSON: {"search_url": "https://..."}'
    )
    try:
        res = llm.generate_json(
            "You infer a website's search results URL from its homepage links and content. Return ONLY valid JSON.",
            prompt,
        )
        cand = str(res.get("search_url") or "").strip()
        if is_valid_url(cand) and _domain_of(cand) == _domain_of(base_url):
            return cand
    except Exception:
        pass
    return None


def run_playwright_search(base_url: str, query: str, location: str = "", timeout_ms: int = 20000) -> dict[str, str] | None:
    """Headless Playwright fallback: open base_url, type query/location into visible search boxes, submit."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return None
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto(base_url, timeout=timeout_ms, wait_until="domcontentloaded")
            page.wait_for_timeout(1500)
            search_sel = 'input[type="search"], input[name*="search" i], input[name*="query" i], input[name="q" i], input[placeholder*="search" i], input[placeholder*="job" i], input[placeholder*="role" i]'
            box = page.locator(search_sel).first
            if box.count() == 0:
                browser.close()
                return None
            box.click(timeout=4000)
            box.fill(query)
            if location.strip() and location.strip().lower() not in ("any", "any location"):
                loc_sel = 'input[name*="loc" i], input[placeholder*="location" i], input[placeholder*="city" i]'
                loc_box = page.locator(loc_sel).first
                if loc_box.count() > 0:
                    loc_box.fill(location.strip())
            box.press("Enter")
            page.wait_for_timeout(3000)
            result = {
                "url": page.url,
                "html": page.content(),
                "markdown": page.inner_text("body", timeout=3000),
            }
            browser.close()
            return result
    except Exception:
        return None


def resolve_search_page(
    base_url: str,
    workflow: dict[str, Any],
    query: str,
    location: str,
    olostep: Any,
    llm: Any,
    emit: Any,
    trace: list[str],
) -> tuple[str, dict[str, Any]]:
    """
    Find or build the search results URL for `base_url` and return (search_url, rich_page_dict).
    Order:
      0) Learned search_recipe if domain matches
      1) Scrape base_url HTML -> parse <form> or common URL patterns
      2) Ask Gemini to propose search URL from homepage HTML/links & validate
      3) Headless Playwright fallback
    """
    recipe = workflow.get("search_recipe") or {}
    recipe_domain = _domain_of("https://" + recipe.get("domain", "")) if recipe.get("domain") else ""
    target_domain = _domain_of(base_url)

    # 0) Learned recipe for matching domain
    if query.strip() and recipe_domain and recipe_domain == target_domain and recipe.get("search_url_template"):
        built = fill_url_template(recipe["search_url_template"], query, location)
        if is_valid_url(built):
            emit("Search URL built", f"Using learned recipe for {target_domain}: {built}", trace)
            try:
                page = _scrape_both(olostep, built)
                emit("Results page loaded", f"Loaded {built}", trace)
                return built, page
            except Exception as exc:
                trace.append(f"Learned search URL failed ({exc}); trying discovery.")

    # 1) Scrape base_url (HTML + Markdown)
    emit("Olostep API", f"Fetching {base_url} to inspect search forms & listings", trace)
    home = _scrape_both(olostep, base_url)
    if not query.strip():
        emit("Results page loaded", f"Loaded {base_url}", trace)
        return base_url, home

    # 1a) HTML <form> discovery
    form_url = discover_search_url_from_html(home.get("html", ""), base_url, query, location)
    if form_url:
        emit("Search URL built", f"Discovered search form URL: {form_url}", trace)
        try:
            page = _scrape_both(olostep, form_url)
            emit("Results page loaded", f"Loaded {form_url}", trace)
            return form_url, page
        except Exception as exc:
            trace.append(f"Form search URL failed ({exc}).")

    # 1b) Common URL patterns on same origin
    origin = f"{urlparse(base_url).scheme}://{urlparse(base_url).netloc}"
    for pat in COMMON_SEARCH_PATHS:
        cand = fill_url_template(origin + pat, query, location)
        if cand.rstrip("/") == base_url.rstrip("/"):
            continue
        try:
            page = _scrape_both(olostep, cand)
            if query.split()[0].lower() in (page.get("markdown") or "").lower():
                emit("Search URL built", f"Matched common search pattern: {cand}", trace)
                emit("Results page loaded", f"Loaded {cand}", trace)
                return cand, page
        except Exception:
            continue

    # 2) Ask Gemini to propose search URL from homepage HTML/links
    emit("Gemini API", f"Inferring search URL for {target_domain} from page links", trace)
    llm_url = propose_search_url_with_llm(llm, base_url, home.get("html", ""), home.get("markdown", ""), query, location)
    if llm_url and llm_url.rstrip("/") != base_url.rstrip("/"):
        emit("Search URL built", f"AI proposed search URL: {llm_url}", trace)
        try:
            page = _scrape_both(olostep, llm_url)
            emit("Results page loaded", f"Loaded {llm_url}", trace)
            return llm_url, page
        except Exception as exc:
            trace.append(f"AI-proposed search URL failed ({exc}).")

    # 3) Headless Playwright fallback
    emit("Playwright", f"Trying interactive search box on {target_domain}", trace)
    pw_res = run_playwright_search(base_url, query, location)
    if pw_res and pw_res.get("markdown"):
        final_url = pw_res["url"]
        emit("Search URL built", f"Interactive search navigated to {final_url}", trace)
        emit("Results page loaded", f"Loaded {final_url}", trace)
        return final_url, pw_res

    # Fallback: use the originally scraped page
    emit("Results page loaded", f"Using {base_url} directly (no separate search URL found)", trace)
    return base_url, home


def _scrape_both(olostep: Any, url: str) -> dict[str, Any]:
    """Use scrape_rich when available (real OlostepClient), or fall back to scrape() (FakeOlostep in tests)."""
    if hasattr(olostep, "scrape_rich"):
        return olostep.scrape_rich(url, formats=("markdown", "html"), wait_before_scraping=1500)
    return {"markdown": olostep.scrape(url), "html": "", "title": "", "status_code": 200}
