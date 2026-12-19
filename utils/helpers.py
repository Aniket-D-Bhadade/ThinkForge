"""Small shared helpers."""
import re
import time
from datetime import datetime
from urllib.parse import urlparse


def make_id(prefix):
    return f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def slugify(text, fallback="workflow"):
    slug = re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")
    return slug or fallback


def clip(text, n):
    text = re.sub(r"\s+", " ", text or "").strip()
    return text if len(text) <= n else text[: n - 1] + "…"


def is_valid_url(url):
    try:
        p = urlparse(url)
    except ValueError:
        return False
    return p.scheme in ("http", "https") and bool(p.netloc) and (
        "." in p.netloc or p.netloc.startswith("localhost")
    )


def parse_urls(raw_text):
    """Split pasted text into (valid_urls, invalid_entries). Adds https:// if missing."""
    valid, invalid = [], []
    for token in re.split(r"[\s,;]+", raw_text or ""):
        token = token.strip()
        if not token:
            continue
        if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", token):
            token = "https://" + token
        if is_valid_url(token):
            if token not in valid:
                valid.append(token)
        else:
            invalid.append(token)
    return valid, invalid


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


def retry(fn, attempts=3, delay=1.5, retry_on=(Exception,)):
    """Call fn(); on failure wait and try again (simple back-off)."""
    last = None
    for i in range(attempts):
        try:
            return fn()
        except retry_on as exc:  # noqa: PERF203
            last = exc
            if i < attempts - 1:
                time.sleep(delay * (i + 1))
    raise last
