"""Runs a learned workflow on new URLs with search discovery, pagination, and verification.

There are NO website-specific rules here. All behaviour comes from the learned workflow
(fields, search_recipe, rules, clarifications) and generic search discovery.
"""
import re
from typing import Any
from urllib.parse import urlparse

import config
from execution.local_browser_client import LocalBrowserClient, detect_login_wall
from execution.olostep_client import OlostepClient, OlostepError
from execution.search_discovery import find_next_page_url, resolve_search_page
from utils.helpers import clip, is_valid_url
from utils.llm_client import LLMError, get_llm

SYSTEM_PROMPT = """You are the execution engine of FlowWork. You apply a workflow that was learned from a human demonstration to a NEW website.
Read the provided page content and find the requested fields.

Strict rules:
- Use ONLY the provided content. Never guess or use outside knowledge.
- For each field, return EVERY distinct candidate value that the pages show. If the pages show two different dates for the same field, return both. Do not choose between them.
- Each candidate needs a short exact quote from the page as evidence, and the source URL it came from.
- If a field is not on the pages, return an empty list for it.
- examples_seen are only hints about format. Never copy them as answers.
- Websites word things differently; use the field description and synonyms to recognise the right information.
- confidence is 0.0 to 1.0: how sure you are that the value answers this field for THIS page's main event or subject.
Return ONLY valid JSON."""

MULTI_SYSTEM_PROMPT = """You are the execution engine of FlowWork. You apply a workflow that was learned from a human demonstration to a NEW website.
Read the provided page content and extract a LIST of distinct matching items (for example, individual job postings or listings) up to the requested limit.

Strict rules:
- Use ONLY the provided content. Never guess or use outside knowledge.
- Never fabricate listings, URLs, salaries, or company names.
- If a FILTER is specified (such as Job Role, Location, or Experience), ONLY include items that reasonably match the filter criteria. Exclude unrelated roles.
- For each matching item, extract the requested fields. Each candidate needs a short exact quote from the page as evidence, and the source URL it came from (use the specific item's posting URL if shown in markdown links, otherwise the page URL).
- Also populate "meta" for each item when available on the page (leave any missing meta value as ""):
  job_title, company_name, location, experience, salary, description (1-2 sentence summary), posted_date, job_url.
- If a field is not shown for an item, return an empty list for that field.
- examples_seen are only hints about format. Never copy them as answers.
- Websites word things differently; use the field description and synonyms to recognise the right information.
- confidence is 0.0 to 1.0: how sure you are that the value answers this field for THAT item.
Return ONLY valid JSON."""

MAX_PAGINATION_PAGES = 3


def _norm_for_match(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


def _item_text_blob(item: dict[str, Any]) -> str:
    parts = [str(v) for v in (item.get("meta") or {}).values() if v]
    for cands in (item.get("fields") or {}).values():
        if isinstance(cands, list):
            for c in cands:
                if isinstance(c, dict) and c.get("value"):
                    parts.append(str(c["value"]))
    return " ".join(parts).lower()


def is_relevant_item(item: dict[str, Any], query: str) -> bool:
    """Confirm an extracted listing actually relates to the requested role/query."""
    q = (query or "").strip().lower()
    if not q:
        return True
    tokens = [t for t in re.split(r"[^a-z0-9+#]+", q) if len(t) >= 2 and t not in ("job", "jobs", "role", "developer", "engineer")]
    if not tokens:
        tokens = [t for t in re.split(r"[^a-z0-9+#]+", q) if len(t) >= 2]
    blob = _item_text_blob(item)
    if not blob:
        return False
    return any(tok in blob for tok in tokens)


def check_location_match(item: dict[str, Any], target_location: str) -> tuple[bool, bool]:
    """
    Verify location on an extracted item.
    Returns (keep, uncertain):
      - (True, False): matches target location or no location filter set
      - (True, True): location missing or ambiguous on the listing -> keep & mark uncertain
      - (False, False): listing explicitly states a different location -> drop
    """
    loc = (target_location or "").strip().lower()
    if not loc or loc in ("any", "any location"):
        return True, False

    meta = item.get("meta") or {}
    item_loc = str(meta.get("location") or "").strip().lower()
    if not item_loc:
        for fname, cands in (item.get("fields") or {}).items():
            if any(k in fname.lower() for k in ("location", "city", "place", "workplace")) and cands:
                item_loc = str(cands[0].get("value") or "").strip().lower()
                break

    if not item_loc or item_loc in ("not available", "not found", "n/a", "-", "unknown"):
        return True, True
    if loc in item_loc or item_loc in loc:
        return True, False
    if "remote" in loc and ("remote" in item_loc or "work from home" in item_loc or "wfh" in item_loc):
        return True, False
    if "remote" in item_loc and "remote" not in loc:
        return True, True
    return False, False


def _workflow_context(workflow: dict[str, Any], pages: list[dict[str, str]]) -> tuple[list[str], str, str, list[str], str]:
    field_lines = []
    for f in workflow["fields"]:
        field_lines.append(
            f'- name: {f["name"]} | label: {f["label"]} | type: {f["type"]} | required: {f["required"]}\n'
            f'  description: {f["description"]}\n'
            f'  synonyms: {", ".join(f["synonyms"]) or "none"}\n'
            f'  format hints (do NOT copy): {", ".join(f["examples_seen"]) or "none"}'
        )
    rules = "\n".join(f"- {r}" for r in workflow["rules"]) or "- none"
    clar = workflow.get("clarifications", "").strip() or "none"
    page_blocks, budget = [], config.MAX_TOTAL_CHARS
    for p in pages:
        chunk = p["markdown"][: min(config.MAX_PAGE_CHARS, budget)]
        budget -= len(chunk)
        page_blocks.append(f"### SOURCE: {p['url']}\n{chunk}")
        if budget <= 0:
            break
    names = ", ".join(f["name"] for f in workflow["fields"])
    return field_lines, rules, clar, page_blocks, names


def _build_prompt(workflow: dict[str, Any], pages: list[dict[str, str]]) -> str:
    field_lines, rules, clar, page_blocks, names = _workflow_context(workflow, pages)
    return (
        f"WORKFLOW OBJECTIVE: {workflow['objective']}\n\n"
        f"FIELDS TO FIND:\n" + "\n".join(field_lines) + "\n\n"
        f"LEARNED RULES:\n{rules}\n\n"
        f"USER CLARIFICATIONS:\n{clar}\n\n"
        "PAGES:\n" + "\n\n".join(page_blocks) + "\n\n"
        "Return JSON like:\n"
        '{"fields": {"<field_name>": [{"value": "...", "evidence": "exact short quote", '
        '"source_url": "...", "confidence": 0.0}]}, "notes": "anything unclear or contradictory"}\n'
        f"Use exactly these field names as keys: {names}"
    )


def _build_multi_prompt(
    workflow: dict[str, Any],
    pages: list[dict[str, str]],
    max_results: int,
    filter_query: str = "",
    location: str = "",
    experience: str = "",
) -> str:
    field_lines, rules, clar, page_blocks, names = _workflow_context(workflow, pages)
    criteria = []
    if filter_query.strip():
        criteria.append(f"Role / Topic: {filter_query.strip()}")
    if location.strip() and location.strip().lower() not in ("any", "any location"):
        criteria.append(f"Location: {location.strip()}")
    if experience.strip() and experience.strip().lower() not in ("any", "any experience"):
        criteria.append(f"Experience: {experience.strip()}")
    filter_block = ("SEARCH CRITERIA (match these): " + " | ".join(criteria) + "\n\n") if criteria else ""
    hints = (workflow.get("search_recipe") or {}).get("result_card_hints", "")
    hints_block = f"RESULT CARD HINTS: {hints}\n\n" if hints else ""
    return (
        f"WORKFLOW OBJECTIVE: {workflow['objective']}\n\n"
        f"{filter_block}{hints_block}"
        f"MAX RESULTS TO RETURN: {max_results}\n\n"
        f"FIELDS TO FIND FOR EACH ITEM:\n" + "\n".join(field_lines) + "\n\n"
        f"LEARNED RULES:\n{rules}\n\n"
        f"USER CLARIFICATIONS:\n{clar}\n\n"
        "PAGES:\n" + "\n\n".join(page_blocks) + "\n\n"
        "Return JSON like:\n"
        '{"items": [{"url": "specific item url or page url", '
        '"meta": {"job_title": "", "company_name": "", "location": "", "experience": "", "salary": "", "description": "", "posted_date": "", "job_url": ""}, '
        '"fields": {"<field_name>": [{"value": "...", "evidence": "exact short quote", '
        '"source_url": "...", "confidence": 0.0}]}}], "notes": "anything unclear or summary of filtering"}\n'
        f"Use exactly these field names as keys: {names}"
    )


class WorkflowExecutor:
    def __init__(self, workflow: dict[str, Any], llm: Any = None, olostep: Any = None, followup: bool | None = None, status_cb: Any = None, use_local_browser: bool = False):
        self.workflow = workflow
        self.llm = llm or get_llm()
        self.use_local_browser = use_local_browser
        self.olostep = olostep or (LocalBrowserClient() if use_local_browser else OlostepClient())
        self.followup = config.ENABLE_FOLLOWUP if followup is None else followup
        self.status_cb = status_cb

    def _emit(self, api: str, reason: str, trace: list[str] | None = None) -> None:
        msg = f"{api}: {reason}"
        if trace is not None:
            trace.append(msg)
        if self.status_cb:
            self.status_cb(api, reason)

    # ---------- public ----------
    def run(
        self,
        urls: list[str],
        progress_cb: Any = None,
        max_results: int = 1,
        filter_query: str = "",
        location: str = "",
        experience: str = "",
    ) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for i, url in enumerate(urls):
            if progress_cb:
                progress_cb(i, len(urls), url, "starting")
            if max_results > 1 or filter_query.strip():
                records.extend(self.run_many(url, max_results=max(1, max_results), filter_query=filter_query, location=location, experience=experience))
            else:
                records.append(self.run_one(url))
            if progress_cb:
                progress_cb(i + 1, len(urls), url, "finished")
        return records

    def run_one(self, url: str) -> dict[str, Any]:
        record: dict[str, Any] = {
            "url": url, "search_url": url, "source_site": urlparse(url).netloc or url,
            "status": "extracted", "error": None, "pages": [], "followup_pages": [],
            "candidates": {}, "meta": {}, "notes": "", "trace": [],
        }
        if not is_valid_url(url):
            record.update(status="error", error="This is not a valid web address.")
            return record
        try:
            self._emit("Olostep API" if not self.use_local_browser else "Local Browser", f"Scraping readable content from {url}", record["trace"])
            rich = self.olostep.scrape_rich(url) if hasattr(self.olostep, "scrape_rich") else {"markdown": self.olostep.scrape(url), "html": ""}
            if detect_login_wall(url, rich.get("markdown", ""), rich.get("html", ""), rich.get("final_url", "")):
                hint = (
                    " Try enabling 'Scrape with my logged-in browser (local Playwright)' on the Run page."
                    if not self.use_local_browser
                    else " Please log in via Settings -> Open browser to log in."
                )
                record.update(status="error", error=f"Login required.{hint}")
                return record
            pages = [{"url": url, "markdown": rich.get("markdown", "")}]
            record["trace"].append(f"Olostep scraped the page ({len(pages[0]['markdown'])} characters).")
            self._emit("Gemini API", f"Extracting learned workflow fields from {url}", record["trace"])
            extraction = self._extract(pages)

            missing = self._missing_required(extraction)
            if missing and self.followup:
                extra = self._followup_pages(url, missing, record["trace"])
                if extra:
                    pages += extra
                    record["followup_pages"] = [p["url"] for p in extra]
                    self._emit("Gemini API", f"Re-extracting missing fields using {len(extra)} follow-up page(s)", record["trace"])
                    extraction = self._extract(pages)
            record["pages"] = [p["url"] for p in pages]
            record["candidates"] = self._clean(extraction, pages, url)
            record["notes"] = str(extraction.get("notes") or "")
        except (OlostepError, LLMError) as exc:
            record.update(status="error", error=str(exc))
        except Exception as exc:
            record.update(status="error", error=f"Unexpected problem: {exc}")
        return record

    def run_many(
        self,
        url: str,
        max_results: int = 10,
        filter_query: str = "",
        location: str = "",
        experience: str = "",
    ) -> list[dict[str, Any]]:
        source_site = urlparse(url).netloc or url
        base: dict[str, Any] = {
            "url": url, "search_url": url, "source_site": source_site, "status": "extracted",
            "error": None, "pages": [], "followup_pages": [], "candidates": {}, "meta": {}, "notes": "", "trace": [],
        }
        if not is_valid_url(url):
            base.update(status="error", error="This is not a valid web address.")
            return [base]
        try:
            search_url, first_page = resolve_search_page(
                url, self.workflow, filter_query, location, self.olostep, self.llm, self._emit, base["trace"]
            )
            base["search_url"] = search_url
            if detect_login_wall(search_url, first_page.get("markdown", ""), first_page.get("html", ""), first_page.get("final_url", "")):
                hint = (
                    " Try enabling 'Scrape with my logged-in browser (local Playwright)' on the Run page after logging in via Settings."
                    if not self.use_local_browser
                    else " Please log in to this site via Settings -> Open browser to log in, then retry."
                )
                base.update(status="error", error=f"Login required on {source_site}.{hint}")
                return [base]
            pages = [{"url": search_url, "markdown": first_page.get("markdown", ""), "html": first_page.get("html", "")}]

            all_items: list[dict[str, Any]] = []
            notes_parts: list[str] = []
            cur_url, cur_html = search_url, first_page.get("html", "")

            for page_num in range(1, MAX_PAGINATION_PAGES + 1):
                cur_pages = [pages[-1]]
                self._emit("Gemini API", f"Extracting listings from page {page_num} of {source_site}", base["trace"])
                extraction = self.llm.generate_json(
                    MULTI_SYSTEM_PROMPT,
                    _build_multi_prompt(self.workflow, cur_pages, max_results, filter_query, location, experience),
                )
                if extraction.get("notes"):
                    notes_parts.append(str(extraction["notes"]))
                batch = extraction.get("items") or []
                if not batch and isinstance(extraction.get("fields"), dict):
                    batch = [{"url": cur_url, "fields": extraction["fields"]}]
                all_items.extend([b for b in batch if isinstance(b, dict)])
                if len(all_items) >= max_results:
                    break
                next_url = find_next_page_url(cur_html, cur_url, page_num + 1)
                if not next_url:
                    break
                self._emit("Olostep API", f"Following pagination page {page_num + 1}: {next_url}", base["trace"])
                next_rich = (
                    self.olostep.scrape_rich(next_url, formats=("markdown", "html"), wait_before_scraping=1500)
                    if hasattr(self.olostep, "scrape_rich")
                    else {"markdown": self.olostep.scrape(next_url), "html": ""}
                )
                pages.append({"url": next_url, "markdown": next_rich.get("markdown", ""), "html": next_rich.get("html", "")})
                cur_url, cur_html = next_url, next_rich.get("html", "")

            if not all_items and self.followup:
                search_desc = " ".join(p for p in (filter_query.strip(), location.strip()) if p and p.lower() not in ("any", "any location"))
                extra = self._followup_pages(search_url, self.workflow["fields"][:2], base["trace"], custom_query=search_desc)
                if extra:
                    pages += extra
                    base["followup_pages"] = [p["url"] for p in extra]
                    self._emit("Gemini API", f"Searching {len(extra)} discovered page(s) on {source_site}", base["trace"])
                    extraction = self.llm.generate_json(
                        MULTI_SYSTEM_PROMPT,
                        _build_multi_prompt(self.workflow, pages, max_results, filter_query, location, experience),
                    )
                    all_items.extend([b for b in (extraction.get("items") or []) if isinstance(b, dict)])

            self._emit("Found listings", f"Found {len(all_items)} raw listing(s) on {source_site}", base["trace"])

            # Relevance + location verification
            relevant_items = [it for it in all_items if is_relevant_item(it, filter_query)]
            kept_items: list[tuple[dict[str, Any], bool]] = []
            for it in relevant_items:
                keep, uncertain = check_location_match(it, location)
                if keep:
                    kept_items.append((it, uncertain))

            if location.strip() and location.strip().lower() not in ("any", "any location"):
                self._emit("Filtered by location", f"Filtered by '{location.strip()}' → {len(kept_items)} matching listing(s)", base["trace"])

            if not kept_items:
                base["pages"] = [p["url"] for p in pages]
                base["candidates"] = {f["name"]: [] for f in self.workflow["fields"]}
                base["notes"] = "; ".join(notes_parts) or f"No matching listings found on {source_site} for '{filter_query}'."
                return [base]

            out: list[dict[str, Any]] = []
            for item, loc_uncertain in kept_items[:max_results]:
                meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
                item_url = str(meta.get("job_url") or item.get("url") or "").strip()
                if not is_valid_url(item_url):
                    item_url = search_url
                cleaned_cands = self._clean({"fields": item.get("fields") or {}}, pages, item_url)
                out.append({
                    "url": item_url,
                    "search_url": search_url,
                    "source_site": source_site,
                    "status": "extracted",
                    "error": None,
                    "pages": [p["url"] for p in pages],
                    "followup_pages": list(base["followup_pages"]),
                    "candidates": cleaned_cands,
                    "meta": {k: str(v).strip() for k, v in meta.items() if v is not None},
                    "location_uncertain": loc_uncertain,
                    "notes": "; ".join(notes_parts),
                    "trace": list(base["trace"]),
                })
            return out or [base]
        except (OlostepError, LLMError) as exc:
            base.update(status="error", error=str(exc))
            return [base]
        except Exception as exc:
            base.update(status="error", error=f"Unexpected problem: {exc}")
            return [base]

    # ---------- steps ----------
    def _extract(self, pages: list[dict[str, str]]) -> dict[str, Any]:
        return self.llm.generate_json(SYSTEM_PROMPT, _build_prompt(self.workflow, pages))

    def _missing_required(self, extraction: dict[str, Any]) -> list[dict[str, Any]]:
        fields = extraction.get("fields") or {}
        missing = []
        for f in self.workflow["fields"]:
            if not f["required"]:
                continue
            cands = fields.get(f["name"]) or []
            if not any(isinstance(c, dict) and str(c.get("value") or "").strip() for c in cands):
                missing.append(f)
        return missing

    def _followup_pages(self, url: str, missing: list[dict[str, Any]], trace: list[str], custom_query: str = "") -> list[dict[str, str]]:
        """Missing something? Ask Olostep for the site's most relevant links and read the top few."""
        if custom_query:
            query = clip(custom_query, 150)
        else:
            words: list[str] = []
            for f in missing:
                words += [f["label"]] + f["synonyms"][:2]
            query = clip(" ".join(words), 150)
        trace.append("Missing: " + ", ".join(f["label"] for f in missing) + ". Looking for related pages.")
        self._emit("Olostep API", f"Discovering links on {url} matching '{query}'", trace)
        try:
            links = self.olostep.discover_links(url, query, top_n=8)
        except OlostepError as exc:
            trace.append(f"Link discovery skipped: {exc}")
            return []
        links = [l for l in links if l.rstrip("/") != url.rstrip("/")][: config.MAX_FOLLOWUP_PAGES]
        trace.append(f"Olostep suggested {len(links)} related page(s).")
        extra = []
        for link in links:
            try:
                self._emit("Olostep API", f"Scraping discovered follow-up page {link}", trace)
                extra.append({"url": link, "markdown": self.olostep.scrape(link)})
                trace.append(f"Read related page: {link}")
            except OlostepError as exc:
                trace.append(f"Could not read {link}: {exc}")
        return extra

    def _clean(self, extraction: dict[str, Any], pages: list[dict[str, str]], main_url: str) -> dict[str, list[dict[str, Any]]]:
        """Keep only well-formed candidates and check each quote really appears on the page."""
        page_text = {p["url"]: _norm_for_match(p["markdown"]) for p in pages}
        all_text = " ".join(page_text.values())
        raw_fields = extraction.get("fields") or {}
        cleaned: dict[str, list[dict[str, Any]]] = {}
        for f in self.workflow["fields"]:
            out = []
            for c in raw_fields.get(f["name"]) or []:
                if not isinstance(c, dict):
                    continue
                value = str(c.get("value") or "").strip()
                if value.lower() in ("", "n/a", "na", "none", "null", "not found", "unknown", "-"):
                    continue
                src = c.get("source_url") if c.get("source_url") in page_text else main_url
                evidence = str(c.get("evidence") or "").strip()
                ev_norm = _norm_for_match(evidence)
                try:
                    conf = max(0.0, min(1.0, float(c.get("confidence", 0.5))))
                except (TypeError, ValueError):
                    conf = 0.5
                out.append({
                    "value": value,
                    "evidence": evidence,
                    "source_url": src,
                    "confidence": conf,
                    "evidence_verified": bool(ev_norm) and (ev_norm in page_text.get(src, "") or ev_norm in all_text),
                })
            cleaned[f["name"]] = out
        return cleaned
