"""Tests for everything that does not need a real browser or real API keys.
Run from the project folder:  python -m unittest discover -s tests -v
Fake LLM / fake Olostep objects are used ONLY here, never in the app.
"""
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from execution.local_browser_client import detect_login_wall
from execution.olostep_client import OlostepError
from execution.search_discovery import discover_search_url_from_html, fill_url_template, find_next_page_url
from execution.workflow_executor import WorkflowExecutor, check_location_match, is_relevant_item
from learning.workflow_learner import LearningError, learn_workflow
from learning.workflow_schema import normalize_workflow
from observation.browser_observer import ensure_profile_dir, is_profile_locked_error, run as run_observer
from observation.event_logger import EventLogger, compact_events, sanitize_event_payload
from storage import workflow_storage as store
from utils.helpers import parse_urls
from verification.result_validator import resolve_conflict, summarize, to_dataframe, validate_record

LEARNED = {
    "workflow_name": "Event Information Research",
    "objective": "Collect key event details",
    "demonstration_summary": {"what_user_did": ["Opened event page", "Highlighted date"], "why": "Compare events"},
    "search_recipe": {
        "domain": "x.com",
        "search_url_template": "https://x.com/events?q={query}&l={location}",
        "params": {"query": "Hackathon", "location": ""},
        "ui_steps": ["Type {query} in search box", "Press Enter"],
        "result_card_hints": "Event cards with title and date",
    },
    "fields": [
        {"name": "event_name", "label": "Event Name", "type": "text", "required": True, "description": "official name"},
        {"name": "event_date", "label": "Event Date", "type": "date", "required": True, "description": "when it happens", "synonyms": ["when"]},
        {"name": "registration_deadline", "label": "Registration Deadline", "type": "date", "required": True, "description": "last day to register", "synonyms": ["last date to apply"]},
        {"name": "fee", "label": "Fee", "type": "money", "required": False, "description": "participation fee"},
    ],
    "rules": ["Prefer official pages"], "verification": ["Flag conflicts"], "uncertainties": ["Which date?"],
}


class FakeLLM:
    """Pretends to be Gemini. Answers depend on which pages appear in the prompt."""
    def generate_json(self, system, prompt):
        if "learning engine" in system:
            return LEARNED
        fields = {}
        def cand(v, ev, url, c=0.9):
            return {"value": v, "evidence": ev, "source_url": url, "confidence": c}
        if "SOURCE: https://a.com/event" in prompt:
            fields = {"event_name": [cand("Alpha Summit", "Alpha Summit 2026", "https://a.com/event")],
                      "event_date": [cand("20 January 2026", "Date: 20 January 2026", "https://a.com/event")],
                      "registration_deadline": [cand("10 January", "Register by 10 January", "https://a.com/event")],
                      "fee": [cand("₹200", "Fee: ₹200", "https://a.com/event")]}
        elif "SOURCE: https://b.com/event" in prompt:
            fields = {"event_name": [cand("Beta Fest", "Beta Fest", "https://b.com/event")],
                      "event_date": [cand("25 January", "Starts 25 January", "https://b.com/event"),
                                     cand("27 January", "Held on 27 January", "https://b.com/event")],
                      "registration_deadline": [], "fee": [cand("Free", "Entry is free", "https://b.com/event")]}
        elif "SOURCE: https://d.com/event" in prompt:
            fields = {"event_name": [cand("Delta Conf", "Delta Conf", "https://d.com/event")],
                      "event_date": [cand("5 March", "5 March", "https://d.com/event")],
                      "registration_deadline": [cand("1 March", "Apply by 1 March", "https://d.com/register")] if "SOURCE: https://d.com/register" in prompt else [],
                      "fee": []}
        return {"fields": fields, "notes": ""}


PAGES = {
    "https://a.com/event": "# Alpha Summit 2026\nDate: 20 January 2026\nRegister by 10 January\nFee: ₹200",
    "https://b.com/event": "# Beta Fest\nStarts 25 January\nHeld on 27 January\nEntry is free",
    "https://d.com/event": "# Delta Conf\n5 March",
    "https://d.com/register": "Apply by 1 March",
}


class FakeOlostep:
    def scrape(self, url):
        if url in PAGES:
            return PAGES[url]
        raise OlostepError("Olostep returned no readable content for this page.")

    def discover_links(self, url, query, top_n=8):
        return ["https://d.com/register"] if "d.com" in url else []


class Tmp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self._old = (config.DEMO_DIR, config.WORKFLOW_DIR, config.RESULT_DIR)
        config.DEMO_DIR, config.WORKFLOW_DIR, config.RESULT_DIR = root / "d", root / "w", root / "r"
        config.ensure_dirs()

    def tearDown(self):
        config.DEMO_DIR, config.WORKFLOW_DIR, config.RESULT_DIR = self._old
        self.tmp.cleanup()

    def make_demo(self, with_events=True):
        path = config.DEMO_DIR / "demo.json"
        lg = EventLogger(path)
        if with_events:
            lg.add("navigate", url="https://x.com/event")
            lg.add("select", url="https://x.com/event", text="20 January", heading="Event Details", context="Date 20 January")
            lg.add("click", url="https://x.com/event", text="Register", href="https://x.com/register")
        else:
            lg.add("navigate", url="https://x.com")
        lg.save()
        return path


class TestHelpers(unittest.TestCase):
    def test_parse_urls(self):
        valid, invalid = parse_urls("example.com/a, https://b.org\nnot a url ftp://x.com")
        self.assertEqual(valid, ["https://example.com/a", "https://b.org"])
        self.assertTrue(invalid)


class TestLearning(Tmp):
    def test_compact_events(self):
        text = compact_events(json.loads(self.make_demo().read_text())["events"])
        self.assertIn('HIGHLIGHT "20 January"', text)
        self.assertIn("CLICK", text)

    def test_learn_with_fake_llm(self):
        wf = learn_workflow(self.make_demo(), llm=FakeLLM())
        self.assertEqual(len(wf["fields"]), 4)
        self.assertTrue(wf["uncertainties"])

    def test_short_demo_rejected(self):
        with self.assertRaises(LearningError):
            learn_workflow(self.make_demo(with_events=False), llm=FakeLLM())

    def test_normalize_requires_fields(self):
        with self.assertRaises(ValueError):
            normalize_workflow({"workflow_name": "x", "fields": []})

    def test_storage_roundtrip(self):
        wf = normalize_workflow(LEARNED)
        wf_id = store.save_workflow(wf)
        self.assertEqual(store.load_workflow(wf_id)["workflow_name"], wf["workflow_name"])
        self.assertEqual(len(store.list_workflows()), 1)
        run_id = store.save_run({"rows": [], "workflow": wf, "created_at": "now"})
        self.assertEqual(store.list_runs()[0]["run_id"], run_id)


class TestExecution(Tmp):
    def setUp(self):
        super().setUp()
        self.wf = normalize_workflow(LEARNED)
        self.exe = WorkflowExecutor(self.wf, llm=FakeLLM(), olostep=FakeOlostep(), followup=True)

    def rows(self, urls):
        return [validate_record(r, self.wf) for r in self.exe.run(urls)]

    def test_clean_conflict_missing_error_and_followup(self):
        rows = self.rows(["https://a.com/event", "https://b.com/event", "https://c.com/event", "https://d.com/event"])
        a, b, c, d = rows
        self.assertEqual(a["status"], "ok")
        self.assertEqual(a["fields"]["event_date"]["value"], "20 January 2026")
        self.assertEqual(b["status"], "conflict")                         # two different dates
        self.assertEqual(b["fields"]["registration_deadline"]["value"], "Not found")
        self.assertEqual(c["status"], "error")                            # page unreadable
        self.assertEqual(d["status"], "ok")                               # deadline found on related page
        self.assertEqual(d["followup_pages"], ["https://d.com/register"])
        self.assertEqual(summarize(rows), {"total": 4, "ok": 2, "needs_review": 0, "conflict": 1, "error": 1})

    def test_resolve_conflict_and_dataframe(self):
        row = self.rows(["https://b.com/event"])[0]
        required = [f["name"] for f in self.wf["fields"] if f["required"]]
        resolve_conflict(row, "event_date", 1, required)
        self.assertEqual(row["fields"]["event_date"]["value"], "27 January")
        self.assertEqual(row["status"], "needs_review")                   # deadline still missing
        df = to_dataframe([row], self.wf)
        self.assertIn("Registration Deadline", df.columns)
        self.assertEqual(df.loc[0, "Registration Deadline"], "Not found")

    def test_same_date_different_wording_is_not_conflict(self):
        record = {"url": "u", "error": None, "candidates": {"event_date": [
            {"value": "20 January", "evidence": "x", "source_url": "u", "confidence": .9, "evidence_verified": True},
            {"value": "January 20, 2026", "evidence": "y", "source_url": "u", "confidence": .9, "evidence_verified": True}]}}
        row = validate_record(record, self.wf)
        self.assertEqual(row["fields"]["event_date"]["status"], "ok")

    def test_invalid_url(self):
        self.assertEqual(self.exe.run_one("nonsense")["status"], "error")


class TestSearchAndRecipe(Tmp):
    def test_recipe_extraction_from_event_log(self):
        path = config.DEMO_DIR / "job_demo.json"
        lg = EventLogger(path)
        lg.add("navigate", url="https://unstop.com/jobs")
        lg.add("input", url="https://unstop.com/jobs", text="Python Developer", name="q", placeholder="Search jobs", trigger="enter")
        lg.add("submit", url="https://unstop.com/jobs", action="https://unstop.com/jobs", method="get", text='{"q":"Python Developer"}')
        lg.add("select", url="https://unstop.com/jobs?q=Python+Developer", text="Python Developer", heading="Role", context="Python Developer Nagpur")
        lg.save()
        log_text = compact_events(json.loads(path.read_text(encoding="utf-8"))["events"])
        self.assertIn("INPUT", log_text)
        self.assertIn("SUBMIT GET", log_text)
        wf = learn_workflow(path, llm=FakeLLM())
        self.assertEqual(wf["search_recipe"]["domain"], "x.com")
        self.assertIn("{query}", wf["search_recipe"]["search_url_template"])

    def test_url_template_filling_with_encoding(self):
        url = fill_url_template("https://site.com/jobs?q={query}&l={location}", "Python Developer", "New Delhi")
        self.assertEqual(url, "https://site.com/jobs?q=Python+Developer&l=New+Delhi")
        url_no_loc = fill_url_template("https://site.com/jobs?q={query}&location={location}", "Python Developer", "Any location")
        self.assertEqual(url_no_loc, "https://site.com/jobs?q=Python+Developer")

    def test_new_domain_html_form_discovery_and_pagination(self):
        html_page = (
            '<html><body><form action="/search-jobs" method="get">'
            '<input type="search" name="keyword" placeholder="Search role"/>'
            '<input type="text" name="loc" placeholder="City"/>'
            '</form><a href="/search-jobs?page=2">Next</a></body></html>'
        )
        found = discover_search_url_from_html(html_page, "https://newboard.org/home", "Python Developer", "Nagpur")
        self.assertEqual(found, "https://newboard.org/search-jobs?keyword=Python+Developer&loc=Nagpur")
        next_pg = find_next_page_url(html_page, "https://newboard.org/search-jobs", page_num=2)
        self.assertEqual(next_pg, "https://newboard.org/search-jobs?page=2")

    def test_relevance_and_location_filtering(self):
        py_nagpur = {"meta": {"job_title": "Python Developer", "location": "Nagpur"}, "fields": {}}
        py_pune = {"meta": {"job_title": "Python Developer", "location": "Pune"}, "fields": {}}
        py_unknown = {"meta": {"job_title": "Python Developer", "location": ""}, "fields": {}}
        java_nagpur = {"meta": {"job_title": "Java Developer", "location": "Nagpur"}, "fields": {}}

        self.assertTrue(is_relevant_item(py_nagpur, "Python Developer"))
        self.assertFalse(is_relevant_item(java_nagpur, "Python Developer"))
        self.assertEqual(check_location_match(py_nagpur, "Nagpur"), (True, False))
        self.assertEqual(check_location_match(py_pune, "Nagpur"), (False, False))
        self.assertEqual(check_location_match(py_unknown, "Nagpur"), (True, True))

    def test_full_run_flow_with_search_discovery(self):
        job_wf = normalize_workflow({
            "workflow_name": "Python Jobs",
            "objective": "Find Python Developer jobs",
            "fields": [
                {"name": "job_title", "label": "Job Title", "type": "text", "required": True},
                {"name": "location", "label": "Location", "type": "text", "required": False},
            ],
        })

        class JobOlostep:
            def scrape_rich(self, url, formats=("markdown", "html"), wait_before_scraping=1500, actions=None):
                if "keyword=" in url:
                    return {
                        "markdown": "Python Developer at Acme Nagpur\nPython Backend at Beta Pune",
                        "html": '<a href="/jobs/1">Python Developer</a>',
                        "title": "Search Results",
                        "status_code": 200,
                    }
                return {
                    "markdown": "Welcome to JobBoard",
                    "html": '<form action="/jobs" method="get"><input name="keyword" type="search"/></form>',
                    "title": "Home",
                    "status_code": 200,
                }

        class JobLLM:
            def generate_json(self, system, prompt):
                return {
                    "items": [
                        {
                            "url": "https://jobboard.test/jobs/1",
                            "meta": {"job_title": "Python Developer", "company_name": "Acme", "location": "Nagpur"},
                            "fields": {
                                "job_title": [{"value": "Python Developer", "evidence": "Python Developer", "source_url": "https://jobboard.test/jobs/1", "confidence": 0.95}],
                                "location": [{"value": "Nagpur", "evidence": "Nagpur", "source_url": "https://jobboard.test/jobs/1", "confidence": 0.9}],
                            },
                        },
                        {
                            "url": "https://jobboard.test/jobs/2",
                            "meta": {"job_title": "Python Backend", "company_name": "Beta", "location": "Pune"},
                            "fields": {
                                "job_title": [{"value": "Python Backend", "evidence": "Python Backend", "source_url": "https://jobboard.test/jobs/2", "confidence": 0.9}],
                                "location": [{"value": "Pune", "evidence": "Pune", "source_url": "https://jobboard.test/jobs/2", "confidence": 0.9}],
                            },
                        },
                    ],
                    "notes": "",
                }

        exe = WorkflowExecutor(job_wf, llm=JobLLM(), olostep=JobOlostep(), followup=False)
        recs = exe.run(["https://jobboard.test/"], max_results=10, filter_query="Python Developer", location="Nagpur")
        self.assertEqual(len(recs), 1)
        self.assertIn("keyword=Python+Developer", recs[0]["search_url"])
        row = validate_record(recs[0], job_wf)
        self.assertEqual(row["fields"]["job_title"]["value"], "Python Developer")

    def test_old_workflow_loads_without_search_recipe(self):
        legacy_path = config.WORKFLOW_DIR / "legacy.json"
        legacy_path.write_text(json.dumps({
            "workflow_name": "Legacy",
            "objective": "Old workflow",
            "fields": [{"name": "title", "label": "Title", "type": "text", "required": True}],
        }), encoding="utf-8")
        loaded = store.load_workflow("legacy")
        self.assertIn("search_recipe", loaded)
        self.assertEqual(loaded["search_recipe"]["domain"], "")


class TestLoggedInBrowser(Tmp):
    def test_profile_path_creation(self):
        target = Path(self.tmp.name) / "nested" / "browser_profile"
        self.assertFalse(target.exists())
        created = ensure_profile_dir(target)
        self.assertTrue(created.exists())
        self.assertEqual(created, target)

    def test_password_and_otp_masking(self):
        p1 = sanitize_event_payload("input", {"input_type": "password", "text": "mySecret123", "cookie": "abc"})
        self.assertEqual(p1["text"], "***")
        self.assertNotIn("cookie", p1)
        p2 = sanitize_event_payload("input", {"input_type": "text", "autocomplete": "current-password", "text": "pass"})
        self.assertEqual(p2["text"], "***")
        p3 = sanitize_event_payload("input", {"input_type": "text", "autocomplete": "one-time-code", "text": "994812"})
        self.assertEqual(p3["text"], "***")
        p4 = sanitize_event_payload("input", {"input_type": "search", "text": "Python Developer"})
        self.assertEqual(p4["text"], "Python Developer")

    def test_login_wall_detection(self):
        self.assertTrue(detect_login_wall("https://site.com/jobs", final_url="https://site.com/login?next=/jobs"))
        self.assertTrue(detect_login_wall("https://site.com/jobs", markdown="Please sign in to continue viewing jobs."))
        self.assertTrue(detect_login_wall("https://site.com/jobs", markdown="Login", html='<form><input type="password"/></form>'))
        self.assertFalse(detect_login_wall("https://site.com/jobs", markdown="Python Developer at Acme Corp " * 30, html="<div>Jobs</div>"))

    def test_mode_switch_persistent_and_cdp_with_fake_playwright(self):
        calls = {"persistent": 0, "cdp": 0, "context_closed": 0, "browser_closed": 0, "init_scripts": 0}

        class FakePage:
            def __init__(self, url="https://example.com"):
                self.url = url
                self.main_frame = self
            def is_closed(self):
                return False
            def on(self, *args):
                pass
            def evaluate(self, *args):
                pass
            def goto(self, *args, **kwargs):
                pass
            def title(self):
                return "Example"
            def inner_text(self, *args, **kwargs):
                return "Sample text"
            def wait_for_timeout(self, *args):
                pass

        class FakeContext:
            def __init__(self):
                self.pages = [FakePage()]
            def expose_function(self, *args):
                pass
            def add_init_script(self, *args):
                calls["init_scripts"] += 1
            def on(self, *args):
                pass
            def new_page(self):
                pg = FakePage()
                self.pages.append(pg)
                return pg
            def close(self):
                calls["context_closed"] += 1

        class FakeBrowser:
            def __init__(self):
                self.contexts = [FakeContext()]
            def close(self):
                calls["browser_closed"] += 1

        class FakeChromium:
            def launch_persistent_context(self, *args, **kwargs):
                calls["persistent"] += 1
                return FakeContext()
            def connect_over_cdp(self, endpoint):
                calls["cdp"] += 1
                self.last_endpoint = endpoint
                return FakeBrowser()

        class FakePW:
            def __init__(self):
                self.chromium = FakeChromium()
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass

        # 1) Persistent mode closes its own context on stop
        stop1 = Path(self.tmp.name) / "stop1.txt"
        stop1.write_text("stop")
        run_observer(out_path=str(Path(self.tmp.name) / "d1.json"), stop_file=stop1, mode="persistent", profile_dir=Path(self.tmp.name) / "prof", playwright_factory=FakePW)
        self.assertEqual(calls["persistent"], 1)
        self.assertEqual(calls["context_closed"], 1)

        # 2) CDP mode connects over CDP and does NOT close user's browser or context
        stop2 = Path(self.tmp.name) / "stop2.txt"
        stop2.write_text("stop")
        run_observer(out_path=str(Path(self.tmp.name) / "d2.json"), stop_file=stop2, mode="cdp", cdp_port=9222, playwright_factory=FakePW)
        self.assertEqual(calls["cdp"], 1)
        self.assertEqual(calls["context_closed"], 1)  # unchanged
        self.assertEqual(calls["browser_closed"], 0)

        # 3) Profile lock detection helper
        self.assertTrue(is_profile_locked_error(RuntimeError("ProcessSingleton: profile is in use")))


class TestApp(unittest.TestCase):
    def test_every_page_renders(self):
        from streamlit.testing.v1 import AppTest
        root = Path(__file__).resolve().parent.parent
        at = AppTest.from_file(str(root / "app.py"), default_timeout=30).run()
        self.assertFalse(at.exception, [e.value for e in at.exception])
        for page in ["Demonstrate", "Review", "Run", "Results", "History", "Dashboard"]:
            at.session_state["nav"] = page
            at.run()
            self.assertFalse(at.exception, f"{page}: {[e.value for e in at.exception]}")


if __name__ == "__main__":
    unittest.main()
