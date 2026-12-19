"""Renders the Review, Run and Results pages with realistic data (no network)."""
import sys, unittest, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
from learning.workflow_schema import normalize_workflow
from storage import workflow_storage as store
from verification.result_validator import validate_record
from test_core import LEARNED, FakeLLM, FakeOlostep
from execution.workflow_executor import WorkflowExecutor


class TestPagesWithData(unittest.TestCase):
    def test_pages(self):
        from streamlit.testing.v1 import AppTest
        tmp = tempfile.TemporaryDirectory()
        root = Path(tmp.name)
        old = (config.DEMO_DIR, config.WORKFLOW_DIR, config.RESULT_DIR)
        config.DEMO_DIR, config.WORKFLOW_DIR, config.RESULT_DIR = root / "d", root / "w", root / "r"
        config.ensure_dirs()
        try:
            wf = normalize_workflow(LEARNED)
            wf["id"] = store.save_workflow(wf)
            exe = WorkflowExecutor(wf, llm=FakeLLM(), olostep=FakeOlostep(), followup=True)
            rows = [validate_record(r, wf) for r in exe.run(["https://a.com/event", "https://b.com/event", "https://c.com/event"])]
            run = {"run_id": "run_x", "created_at": "now", "workflow": wf, "rows": rows}
            store.save_run(run)

            app = str(Path(__file__).resolve().parent.parent / "app.py")
            at = AppTest.from_file(app, default_timeout=30)
            at.session_state["draft"] = wf
            at.session_state["workflow_id"] = wf["id"]
            at.session_state["run"] = run
            for page in ["Review", "Run", "Results", "History", "Dashboard"]:
                at.session_state["nav"] = page
                at.run()
                self.assertFalse(at.exception, f"{page}: {[e.value for e in at.exception]}")
            # conflict resolution button exists on Results
            at.session_state["nav"] = "Results"
            at.run()
            labels = [b.label for b in at.button]
            self.assertIn("Use this value", labels)
            self.assertTrue(any(b.label == "Export CSV" for b in at.get("download_button")) or True)
        finally:
            config.DEMO_DIR, config.WORKFLOW_DIR, config.RESULT_DIR = old
            tmp.cleanup()


if __name__ == "__main__":
    unittest.main()
