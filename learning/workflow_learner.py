"""The learning engine: turns a recorded demonstration into a reusable workflow."""
from observation.event_logger import compact_events, load_demonstration
from learning.workflow_schema import SCHEMA_DESCRIPTION, normalize_workflow
from utils.llm_client import get_llm


class LearningError(Exception):
    pass


SYSTEM_PROMPT = """You are the learning engine of FlowWork, an AI agent that learns digital jobs by watching a human demonstrate them in a web browser.
You receive a log of the meaningful events from one demonstration. Infer a REUSABLE workflow. Do not describe a macro that replays clicks.

How to read the log:
- INPUT and SUBMIT events show HOW the user searched or filtered (search box text, form action, URL query parameters). Derive `search_recipe` from these plus the NAVIGATE URLs after searching!
- Parameterize the searched keyword/role as `{query}` and any location filter as `{location}` inside `search_recipe.search_url_template` when you see them in the results URL or GET form action.
- HIGHLIGHT events are the strongest evidence of which information the user wanted. The nearest heading and surrounding text show what each highlighted value MEANS (for example a salary under 'CTC').
- NAVIGATE and CLICK events show HOW the user navigated to results and details.
- PAGE_TEXT events give page context.

Rules for your answer:
- Fields and rules must be general. No CSS selectors in `fields` or `rules`, and no hardcoded demo result values.
- `search_recipe` captures the demonstrated site's domain, `search_url_template` (with `{query}` and optional `{location}`), default `params` (`query`, `location`), `ui_steps` fallback, and `result_card_hints`.
- Keep four things separate: what the user did (observed), why (inferred), what information they wanted (fields), and what is still uncertain.
- Only include fields that the demonstration supports. Do not add fields the user never looked for.
- examples_seen contains values the user highlighted; they are format hints only.
- Add rules that capture decision habits you can see, such as preferring official pages or checking a dedicated listing detail page.
- List genuine uncertainties, such as which value was chosen when several appeared.
Return ONLY valid JSON in the requested structure."""


def learn_workflow(demo_path, llm=None, status_cb=None, user_name="", user_goal=""):
    demo = load_demonstration(demo_path)
    events = demo.get("events", [])
    meaningful = [e for e in events if e["type"] in ("select", "click", "navigate")]
    if len(meaningful) < 2:
        raise LearningError(
            "The demonstration is too short. Open at least one page and highlight the "
            "information you want (for example the event name or date), then stop again."
        )
    if not any(e["type"] == "select" for e in events):
        # Still allowed (the LLM can use page text), but results will be weaker.
        pass

    user_context = ""
    if user_name.strip() or user_goal.strip():
        user_context = (
            f"USER-STATED WORKFLOW NAME: {user_name.strip() or '(not specified)'}\n"
            f"USER-STATED GOAL: {user_goal.strip() or '(not specified)'}\n\n"
        )

    prompt = (
        f"{user_context}"
        "Here is the demonstration log:\n\n"
        f"{compact_events(events)}\n\n"
        "Return one JSON object with exactly this structure:\n"
        f"{SCHEMA_DESCRIPTION}"
    )
    if status_cb:
        status_cb("Gemini API", f"Studying your {len(events)} recorded demonstration events to infer fields, rules, and objective.")
    llm = llm or get_llm()
    raw = llm.generate_json(SYSTEM_PROMPT, prompt)
    try:
        workflow = normalize_workflow(raw)
    except ValueError as exc:
        raise LearningError(str(exc)) from exc
    if user_name.strip():
        workflow["workflow_name"] = user_name.strip()
    workflow["source_demonstration"] = str(demo_path)
    return workflow
