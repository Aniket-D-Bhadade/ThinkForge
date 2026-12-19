"""Opens a visible browser (persistent Chrome profile or CDP attach) and records user actions.

Runs as a separate process started by Streamlit (Playwright + Streamlit don't share a loop well).
Modes:
  - persistent (default): launches real Chrome (fallback to Chromium) with data/browser_profile
  - cdp: attaches to user's running Chrome via --remote-debugging-port and disconnects on stop
"""
import argparse
import sys
from pathlib import Path
from typing import Any

import config
from observation.event_logger import EventLogger
from utils.helpers import clip

INIT_SCRIPT = (Path(__file__).parent / "observer.js").read_text(encoding="utf-8")


def ensure_profile_dir(profile_dir: Path | str | None = None) -> Path:
    path = Path(profile_dir) if profile_dir else config.BROWSER_PROFILE_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def is_profile_locked_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in ("processsingleton", "singletonlock", "already running", "profile is in use", "lock"))


def launch_persistent_browser(p: Any, profile_dir: Path, headless: bool = False) -> Any:
    """Launch real Chrome with persistent profile, falling back to bundled Chromium."""
    try:
        return p.chromium.launch_persistent_context(
            str(profile_dir),
            channel="chrome",
            headless=headless,
            no_viewport=True,
        )
    except Exception as exc:
        if is_profile_locked_error(exc):
            raise
        # Chrome not installed or channel unavailable -> fall back to bundled Chromium
        return p.chromium.launch_persistent_context(
            str(profile_dir),
            headless=headless,
            no_viewport=True,
        )


def run(
    out_path: str | None = None,
    stop_file: str | Path = "stop.txt",
    start_url: str | None = None,
    mode: str = "persistent",
    cdp_port: int = 9222,
    profile_dir: Path | str | None = None,
    login_only: bool = False,
    playwright_factory: Any = None,
) -> None:
    if playwright_factory is None:
        from playwright.sync_api import sync_playwright
        playwright_factory = sync_playwright

    logger = EventLogger(out_path) if (out_path and not login_only) else None
    stop_path = Path(stop_file)
    pending: list[Any] = []

    def handle_js_event(payload: dict[str, Any]) -> None:
        if not logger:
            return
        kind = payload.pop("kind", "event")
        for key in ("text", "context", "heading"):
            if key in payload:
                payload[key] = clip(payload[key], 400)
        logger.add(kind, **payload)

    def watch_page(page: Any) -> None:
        if not logger:
            return

        def on_nav(frame: Any) -> None:
            if frame == page.main_frame and frame.url and not frame.url.startswith("about:"):
                logger.add("navigate", url=frame.url)

        page.on("framenavigated", on_nav)
        page.on("load", lambda pg: pending.append(pg))

    def snapshot(page: Any) -> None:
        if not logger:
            return
        try:
            title = page.title()
            text = page.inner_text("body", timeout=3000)
        except Exception:
            return
        if page.url.startswith("about:"):
            return
        logger.add("page_text", url=page.url, title=title, text=clip(text, 2500))

    browser_to_close = None
    context_to_close = None

    try:
        with playwright_factory() as p:
            if mode == "cdp":
                browser = p.chromium.connect_over_cdp(f"http://127.0.0.1:{int(cdp_port)}")
                context = browser.contexts[0] if browser.contexts else browser.new_context()
                # Do NOT close the user's running browser on stop
            else:
                prof = ensure_profile_dir(profile_dir)
                context = launch_persistent_browser(p, prof, headless=False)
                context_to_close = context

            if not login_only:
                try:
                    context.expose_function("flowworkLog", handle_js_event)
                except Exception:
                    pass
                context.add_init_script(INIT_SCRIPT)
                context.on("page", watch_page)
                for existing in list(context.pages):
                    watch_page(existing)
                    try:
                        existing.evaluate(INIT_SCRIPT)
                    except Exception:
                        pass

            page = context.pages[0] if (mode == "cdp" and context.pages and not start_url) else context.new_page()
            if start_url:
                try:
                    page.goto(start_url, timeout=30000)
                except Exception as exc:
                    print(f"Could not open start URL: {exc}", file=sys.stderr)

            print("FlowWork observer running. Waiting for stop signal...", flush=True)
            while not stop_path.exists():
                try:
                    alive = [pg for pg in context.pages if not pg.is_closed()]
                    if not alive:
                        break
                    while pending:
                        snapshot(pending.pop(0))
                    alive[0].wait_for_timeout(400)
                except Exception:
                    break

            if logger:
                try:
                    for pg in [pg for pg in context.pages if not pg.is_closed()]:
                        snapshot(pg)
                except Exception:
                    pass
                logger.add("stop")

            if context_to_close is not None:
                try:
                    context_to_close.close()
                except Exception:
                    pass
            if browser_to_close is not None:
                try:
                    browser_to_close.close()
                except Exception:
                    pass
    except Exception as exc:
        if is_profile_locked_error(exc):
            print(
                "This FlowWork browser profile is already in use. "
                "Please close the other FlowWork browser window and try again.",
                file=sys.stderr,
            )
        else:
            print(f"Observer error: {exc}", file=sys.stderr)
            if "Executable doesn't exist" in str(exc):
                print("Run:  playwright install chromium", file=sys.stderr)
        if logger:
            logger.save()
        sys.exit(1)

    if logger:
        logger.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None)
    parser.add_argument("--stop-file", required=True)
    parser.add_argument("--start-url", default=None)
    parser.add_argument("--mode", choices=["persistent", "cdp"], default="persistent")
    parser.add_argument("--cdp-port", type=int, default=9222)
    parser.add_argument("--profile-dir", default=None)
    parser.add_argument("--login-only", action="store_true")
    args = parser.parse_args()
    run(
        out_path=args.out,
        stop_file=args.stop_file,
        start_url=args.start_url,
        mode=args.mode,
        cdp_port=args.cdp_port,
        profile_dir=args.profile_dir,
        login_only=args.login_only,
    )
