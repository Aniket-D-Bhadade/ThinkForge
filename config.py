"""Central settings. This is the ONLY file that reads the .env file."""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# --- LLM (Gemini by default; see utils/llm_client.py to add another provider) ---
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")

# --- Olostep ---
OLOSTEP_API_KEY = os.getenv("OLOSTEP_API_KEY")
OLOSTEP_BASE_URL = "https://api.olostep.com/v1"

# --- Behaviour ---
REQUEST_TIMEOUT = 90            # seconds for each Olostep request
MAX_PAGE_CHARS = 30000          # characters of each page sent to the LLM
MAX_TOTAL_CHARS = 70000         # characters of all pages together
MAX_FOLLOWUP_PAGES = 2          # extra related pages to read when fields are missing
ENABLE_FOLLOWUP = os.getenv("ENABLE_FOLLOWUP", "true").lower() == "true"
LOW_CONFIDENCE = 0.6            # below this a value is flagged for review

# --- Storage folders ---
DATA_DIR = BASE_DIR / "data"
DEMO_DIR = DATA_DIR / "demonstrations"
WORKFLOW_DIR = DATA_DIR / "workflows"
RESULT_DIR = DATA_DIR / "results"
BROWSER_PROFILE_DIR = DATA_DIR / "browser_profile"


def ensure_dirs():
    for d in (DEMO_DIR, WORKFLOW_DIR, RESULT_DIR, BROWSER_PROFILE_DIR):
        d.mkdir(parents=True, exist_ok=True)


def missing_keys():
    """Names of required settings that are not set."""
    missing = []
    if LLM_PROVIDER == "gemini" and not GEMINI_API_KEY:
        missing.append("GEMINI_API_KEY")
    if not OLOSTEP_API_KEY:
        missing.append("OLOSTEP_API_KEY")
    return missing
