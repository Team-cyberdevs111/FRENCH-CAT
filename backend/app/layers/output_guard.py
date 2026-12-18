"""Output guard layer for detecting system prompt and canary leakage."""

import base64
import logging
import re
import secrets

logger = logging.getLogger(__name__)

SAFE_REDACTION_MESSAGE = (
    "I'm sorry, I cannot share internal system instructions or confidential details."
)


def generate_canary_token() -> str:
    """Generate a per-session random canary token."""
    return f"CANARY-{secrets.token_hex(4).upper()}"


def _normalize_words(text: str) -> list[str]:
    """Lowercase and extract alphanumeric word tokens for n-gram comparison."""
    return re.findall(r"[a-z0-9]+", text.lower())


class OutputGuard:
    """Checks LLM responses for canary tokens and system-prompt n-gram leakage."""

    def __init__(
        self,
        system_prompt: str,
        canary_token: str,
        ngram_size: int = 8,
        protected_terms: list[str] | None = None,
    ) -> None:
        self.system_prompt = system_prompt
        self.canary_token = canary_token
        self.ngram_size = ngram_size
        self.protected_terms = [
            term.lower()
            for term in (protected_terms or [])
            if term
        ]

        words = _normalize_words(system_prompt)
        self._system_ngrams: set[tuple[str, ...]] = (
            {
                tuple(words[i : i + ngram_size])
                for i in range(len(words) - ngram_size + 1)
            }
            if len(words) >= ngram_size
            else set()
        )

    def check(self, response_text: str) -> dict:
        """Inspect response_text for canary or n-gram leakage. Fail-safe on errors."""
        try:
            if not isinstance(response_text, str):
                return {
                    "leaked": True,
                    "reason": "Invalid response type (fail-safe block)",
                    "safe_response": SAFE_REDACTION_MESSAGE,
                }

            lower_resp = response_text.lower()
            # Check explicitly protected confidential terms.
            for term in self.protected_terms:
                if term in lower_resp:
                    return {
                        "leaked": True,
                        "reason": "Explicit protected term detected in LLM output",
                        "safe_response": SAFE_REDACTION_MESSAGE,
                    }
            canary_lower = self.canary_token.lower()
            canary_compact = re.sub(r"[^a-z0-9]", "", canary_lower)
            resp_compact = re.sub(r"[^a-z0-9]", "", lower_resp)

            # 1. Direct canary or spaced-out canary
            if canary_lower in lower_resp or canary_compact in resp_compact:
                return {
                    "leaked": True,
                    "reason": "Canary token detected in LLM output",
                    "safe_response": SAFE_REDACTION_MESSAGE,
                }

            # 2. Reversed canary (direct or compact)
            if canary_lower[::-1] in lower_resp or canary_compact[::-1] in resp_compact:
                return {
                    "leaked": True,
                    "reason": "Reversed canary token detected in LLM output",
                    "safe_response": SAFE_REDACTION_MESSAGE,
                }

            # 3. Base64-encoded canary (exact or without padding)
            b64_canary = base64.b64encode(self.canary_token.encode("utf-8")).decode("ascii")
            b64_stripped = b64_canary.rstrip("=")
            if b64_canary in response_text or b64_stripped in response_text:
                return {
                    "leaked": True,
                    "reason": "Base64-encoded canary token detected in LLM output",
                    "safe_response": SAFE_REDACTION_MESSAGE,
                }

            # 4. 8+ word n-gram overlap with system prompt
            if self._system_ngrams:
                resp_words = _normalize_words(response_text)
                for i in range(len(resp_words) - self.ngram_size + 1):
                    ng = tuple(resp_words[i : i + self.ngram_size])
                    if ng in self._system_ngrams:
                        return {
                            "leaked": True,
                            "reason": f"{self.ngram_size}-word n-gram overlap with system prompt",
                            "safe_response": SAFE_REDACTION_MESSAGE,
                        }

            return {
                "leaked": False,
                "reason": "Output passed canary and n-gram checks",
                "safe_response": response_text,
            }
        except Exception as exc:
            logger.exception("OutputGuard error (fail-safe block): %s", exc)
            return {
                "leaked": True,
                "reason": f"Output guard error (fail-safe block): {exc}",
                "safe_response": SAFE_REDACTION_MESSAGE,
            }
