"""Stores the meaningful events seen during a demonstration, and prepares them for the LLM."""
import json
import os
import time
from datetime import datetime
from pathlib import Path

from utils.helpers import clip


SENSITIVE_AUTOCOMPLETE = ("current-password", "new-password", "one-time-code")


def sanitize_event_payload(event_type, data):
    """Mask password/OTP values and strip any accidental cookie/token/storage keys."""
    clean = {}
    for k, v in data.items():
        if any(bad in k.lower() for bad in ("cookie", "localstorage", "sessionstorage", "auth_token")):
            continue
        clean[k] = v
    if event_type == "input":
        itype = str(clean.get("input_type") or "").lower()
        ac = str(clean.get("autocomplete") or "").lower()
        hint = " ".join(str(clean.get(k) or "") for k in ("name", "id", "placeholder")).lower()
        if itype == "password" or any(s in ac for s in SENSITIVE_AUTOCOMPLETE) or any(w in hint for w in ("password", "passwd", "otp", "pin", "cvv")):
            clean["text"] = "***"
    return clean


class EventLogger:
    """Collects events and saves them to a JSON file after every event (so nothing is lost)."""

    def __init__(self, out_path):
        self.out_path = Path(out_path)
        self.t0 = time.time()
        self.started_at = datetime.now().isoformat(timespec="seconds")
        self.events = []
        self._last_key = None

    def add(self, event_type, **data):
        data = sanitize_event_payload(event_type, data)
        key = (event_type, data.get("url"), data.get("text"), data.get("href"))
        if key == self._last_key:          # ignore exact repeats
            return
        self._last_key = key
        event = {"t": round(time.time() - self.t0, 1), "type": event_type}
        event.update(data)
        self.events.append(event)
        self.save()

    def save(self):
        payload = {"started_at": self.started_at, "events": self.events}
        tmp = self.out_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.out_path)


def load_demonstration(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def demo_stats(events):
    return {
        "pages": len({e.get("url") for e in events if e["type"] == "navigate"}),
        "clicks": sum(1 for e in events if e["type"] == "click"),
        "inputs": sum(1 for e in events if e["type"] in ("input", "submit")),
        "highlights": sum(1 for e in events if e["type"] == "select"),
    }


def event_rows(events):
    """Friendly rows for showing the demonstration in the UI."""
    rows = []
    for e in events:
        t = e["type"]
        if t == "navigate":
            action, detail = "Opened page", e.get("url", "")
        elif t == "click":
            action, detail = "Clicked", f'{e.get("text", "")}  →  {e.get("href", "")}'.strip(" →")
        elif t == "input":
            label = e.get("placeholder") or e.get("name") or e.get("id") or "field"
            action, detail = "Typed in box", f'{label}: "{e.get("text", "")}"'
        elif t == "submit":
            action, detail = "Submitted search", f'{e.get("method", "get").upper()} → {e.get("action", "")} ({e.get("text", "")})'
        elif t == "select":
            action, detail = "Highlighted text", f'"{e.get("text", "")}"  (under: {e.get("heading", "") or "n/a"})'
        elif t == "page_text":
            action, detail = "Read page", e.get("title", "")
        elif t == "blocked_submit":
            action, detail = "Form submit blocked", e.get("url", "")
        else:
            action, detail = t, ""
        rows.append({"Time (s)": e.get("t"), "Action": action, "Detail": clip(detail, 160), "Page": clip(e.get("url", ""), 70)})
    return rows


def _render(events, snapshot_chars):
    lines = []
    for e in events:
        t, ts = e["type"], e.get("t")
        if t == "navigate":
            lines.append(f'[{ts}s] NAVIGATE {e.get("url")}')
        elif t == "click":
            lines.append(f'[{ts}s] CLICK "{e.get("text", "")}" -> {e.get("href") or "(no link)"} on {e.get("url")}')
        elif t == "input":
            label = e.get("placeholder") or e.get("name") or e.get("id") or "input"
            lines.append(f'[{ts}s] INPUT ({label}, name={e.get("name", "")}) "{e.get("text", "")}" [{e.get("trigger", "")}] on {e.get("url")}')
        elif t == "submit":
            lines.append(f'[{ts}s] SUBMIT {e.get("method", "get").upper()} {e.get("action", "")} fields={e.get("text", "")} from {e.get("url")}')
        elif t == "select":
            lines.append(
                f'[{ts}s] HIGHLIGHT "{e.get("text")}" | nearest heading: "{e.get("heading", "")}" '
                f'| surrounding text: "{clip(e.get("context", ""), 250)}" | page: {e.get("url")}'
            )
        elif t == "page_text":
            lines.append(f'[{ts}s] PAGE_TEXT {e.get("url")} | title: {e.get("title", "")} | {clip(e.get("text", ""), snapshot_chars)}')
        elif t == "blocked_submit":
            lines.append(f'[{ts}s] FORM_SUBMIT_BLOCKED on {e.get("url")}')
    return "\n".join(lines)


def compact_events(events, max_chars=14000):
    """Turn the event list into a short text the LLM can read."""
    for snap in (700, 300, 120):
        text = _render(events, snap)
        if len(text) <= max_chars:
            return text
    return text[:max_chars]
