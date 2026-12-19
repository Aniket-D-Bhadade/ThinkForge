"""The shape of a learned workflow, and helpers to keep it clean."""
from typing import Any

from utils.helpers import now_iso, slugify

FIELD_TYPES = ["text", "date", "money", "datetime", "number", "url"]

# This text is shown to the LLM so it returns the right structure.
SCHEMA_DESCRIPTION = """{
  "workflow_name": "short name, e.g. Python Developer Job Search",
  "objective": "one sentence: what the user is trying to achieve",
  "demonstration_summary": {
    "what_user_did": ["ordered, plain-language steps that were OBSERVED"],
    "why": "the inferred purpose behind those steps"
  },
  "search_recipe": {
    "domain": "domain where user demonstrated searching, e.g. unstop.com",
    "search_url_template": "reusable URL template with {query} and optional {location}, e.g. https://unstop.com/jobs?search={query}&location={location} (or empty string if unknown)",
    "params": {
      "query": "default keyword/role the user searched for, e.g. Python Developer",
      "location": "default location the user filtered by, or empty string"
    },
    "ui_steps": ["fallback UI steps if URL template is unavailable, e.g. Click search box, Type {query}, Press Enter"],
    "result_card_hints": "short hint describing how result cards/listings appear on the results page"
  },
  "fields": [
    {
      "name": "snake_case id, e.g. job_title",
      "label": "Human label, e.g. Job Title",
      "type": "one of: text, date, money, datetime, number, url",
      "required": true,
      "description": "what this field means, in general terms (not tied to one website)",
      "synonyms": ["other wordings websites may use, e.g. role, position"],
      "examples_seen": ["values the user highlighted in the demo (format hints only)"]
    }
  ],
  "rules": ["reusable, website-independent guidance on how to find and choose each value"],
  "verification": ["checks to run on results, e.g. flag missing fields, flag conflicting values"],
  "uncertainties": ["decisions the demonstration did not make clear"]
}"""


def empty_search_recipe() -> dict[str, Any]:
    return {
        "domain": "",
        "search_url_template": "",
        "params": {"query": "", "location": ""},
        "ui_steps": [],
        "result_card_hints": "",
    }


def empty_workflow() -> dict[str, Any]:
    return {
        "workflow_name": "Untitled workflow",
        "objective": "",
        "demonstration_summary": {"what_user_did": [], "why": ""},
        "search_recipe": empty_search_recipe(),
        "fields": [],
        "rules": [],
        "verification": [],
        "uncertainties": [],
        "clarifications": "",
    }


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [v.strip() for v in value.replace("\n", ",").split(",") if v.strip()]
    return [str(v).strip() for v in value if str(v).strip()]


def normalize_search_recipe(raw: Any) -> dict[str, Any]:
    """Normalize search_recipe safely; old workflows without one get clean defaults."""
    recipe = empty_search_recipe()
    if not isinstance(raw, dict):
        return recipe
    recipe["domain"] = str(raw.get("domain") or "").strip().lower()
    recipe["search_url_template"] = str(raw.get("search_url_template") or "").strip()
    params = raw.get("params") if isinstance(raw.get("params"), dict) else {}
    recipe["params"] = {
        "query": str(params.get("query") or "").strip(),
        "location": str(params.get("location") or "").strip(),
    }
    recipe["ui_steps"] = _as_list(raw.get("ui_steps"))
    recipe["result_card_hints"] = str(raw.get("result_card_hints") or "").strip()
    return recipe


def normalize_workflow(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Fill in defaults and fix small mistakes so the rest of the app can trust the data."""
    wf = empty_workflow()
    wf.update({k: v for k, v in (raw or {}).items() if k in wf or k in ("source_demonstration", "created_at", "id")})
    wf["workflow_name"] = str(wf.get("workflow_name") or "Untitled workflow").strip()
    wf["objective"] = str(wf.get("objective") or "").strip()

    summary = wf.get("demonstration_summary") or {}
    wf["demonstration_summary"] = {
        "what_user_did": _as_list(summary.get("what_user_did")),
        "why": str(summary.get("why") or ""),
    }
    wf["search_recipe"] = normalize_search_recipe(wf.get("search_recipe"))

    fields, seen = [], set()
    for f in wf.get("fields") or []:
        if isinstance(f, str):
            f = {"name": f}
        name = slugify(f.get("name") or f.get("label") or "")
        if not name or name in seen:
            continue
        seen.add(name)
        ftype = str(f.get("type") or "text").lower()
        fields.append({
            "name": name,
            "label": str(f.get("label") or name.replace("_", " ").title()),
            "type": ftype if ftype in FIELD_TYPES else "text",
            "required": bool(f.get("required", True)),
            "description": str(f.get("description") or ""),
            "synonyms": _as_list(f.get("synonyms")),
            "examples_seen": _as_list(f.get("examples_seen")),
        })
    if not fields:
        raise ValueError("The workflow has no fields. Add at least one field to collect.")
    wf["fields"] = fields

    for key in ("rules", "verification", "uncertainties"):
        wf[key] = _as_list(wf.get(key))
    wf["clarifications"] = str(wf.get("clarifications") or "")
    wf["created_at"] = wf.get("created_at") or now_iso()
    wf["version"] = 2
    return wf
