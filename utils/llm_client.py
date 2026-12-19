"""One small interface for the LLM, so the provider can be swapped.

To add another provider (OpenAI, Anthropic, ...):
  1. Write a class like GeminiLLM with a generate_json(system, prompt) method.
  2. Add it to get_llm() below and set LLM_PROVIDER in .env.
"""
import json
import re

import config
from utils.helpers import retry


class LLMError(Exception):
    """Raised with a clear message when the LLM cannot be used."""


def parse_json_loose(text):
    """Parse JSON even if the model wrapped it in ```json fences or added extra words."""
    if not text:
        raise LLMError("The model returned an empty answer.")
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                pass
    raise LLMError("The model did not return valid JSON. Please try again.")


class GeminiLLM:
    def __init__(self, api_key, model):
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise LLMError("Install the Gemini SDK:  pip install google-genai") from exc
        self._types = types
        self._client = genai.Client(api_key=api_key)
        self._model = model

    def generate_json(self, system, prompt):
        """Ask the model for a JSON answer and return it as a Python dict."""
        cfg = self._types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            temperature=0.1,
        )

        def call():
            resp = self._client.models.generate_content(model=self._model, contents=prompt, config=cfg)
            return parse_json_loose(resp.text)

        try:
            return retry(call, attempts=3, delay=2)
        except LLMError:
            raise
        except Exception as exc:
            msg = str(exc)
            if "API key" in msg or "401" in msg or "403" in msg:
                raise LLMError("Gemini rejected the API key. Check GEMINI_API_KEY in .env.") from exc
            if "429" in msg or "quota" in msg.lower():
                raise LLMError("Gemini rate limit or quota reached. Wait a minute and try again.") from exc
            if "404" in msg or "not found" in msg.lower():
                raise LLMError(f"Gemini model '{self._model}' was not found. Change GEMINI_MODEL in .env.") from exc
            raise LLMError(f"Gemini request failed: {msg[:200]}") from exc


def get_llm():
    if config.LLM_PROVIDER == "gemini":
        if not config.GEMINI_API_KEY:
            raise LLMError("GEMINI_API_KEY is missing. Add it to your .env file.")
        return GeminiLLM(config.GEMINI_API_KEY, config.GEMINI_MODEL)
    raise LLMError(f"Unknown LLM_PROVIDER '{config.LLM_PROVIDER}'. Supported: gemini.")
