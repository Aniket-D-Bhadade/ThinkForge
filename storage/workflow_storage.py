"""Reads and writes workflows, demonstrations and results as JSON files in data/."""
import json
from pathlib import Path

import config
from utils.helpers import make_id, slugify


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------- workflows ----------
def save_workflow(workflow):
    wf_id = workflow.get("id") or slugify(workflow["workflow_name"])
    workflow = {**workflow, "id": wf_id}
    _write(config.WORKFLOW_DIR / f"{wf_id}.json", workflow)
    return wf_id


from learning.workflow_schema import normalize_search_recipe


def _ensure_compat(wf: dict) -> dict:
    if isinstance(wf, dict) and "search_recipe" not in wf:
        wf = {**wf, "search_recipe": normalize_search_recipe(None)}
    return wf


def load_workflow(wf_id):
    return _ensure_compat(_read(config.WORKFLOW_DIR / f"{wf_id}.json"))


def list_workflows():
    items = []
    for p in sorted(config.WORKFLOW_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            items.append(_ensure_compat(_read(p)))
        except (json.JSONDecodeError, OSError):
            continue
    return items


def delete_workflow(wf_id):
    p = config.WORKFLOW_DIR / f"{wf_id}.json"
    if p.exists():
        p.unlink()


# ---------- demonstrations ----------
def list_demonstrations():
    items = []
    for p in sorted(config.DEMO_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            data = _read(p)
        except (json.JSONDecodeError, OSError):
            continue
        items.append({"path": str(p), "name": p.stem, "started_at": data.get("started_at", ""), "events": len(data.get("events", []))})
    return items


# ---------- execution results ----------
def save_run(run):
    run_id = run.get("run_id") or make_id("run")
    run = {**run, "run_id": run_id}
    _write(config.RESULT_DIR / f"{run_id}.json", run)
    return run_id


def load_run(run_id):
    return _read(config.RESULT_DIR / f"{run_id}.json")


def list_runs():
    items = []
    for p in sorted(config.RESULT_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            r = _read(p)
        except (json.JSONDecodeError, OSError):
            continue
        rows = r.get("rows", [])
        sites = sorted({row.get("source_site") or row.get("url", "") for row in rows if row.get("url")})
        err_count = sum(1 for row in rows if row.get("error"))
        ok_count = sum(1 for row in rows if not row.get("error"))
        if rows and err_count == len(rows):
            status = "Failed"
        elif err_count > 0:
            status = "Partial"
        else:
            status = "Success"
        dur = r.get("duration_sec")
        items.append({
            "run_id": r.get("run_id", p.stem),
            "created_at": r.get("created_at", ""),
            "workflow": r.get("workflow", {}).get("workflow_name", ""),
            "websites": len(sites),
            "results": ok_count,
            "status": status,
            "duration": f"{dur:.1f}s" if isinstance(dur, (int, float)) else "—",
            "urls": len(rows),
        })
    return items
