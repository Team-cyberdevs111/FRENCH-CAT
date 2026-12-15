"""Input normalization and de-obfuscation layer for PromptShield."""

import base64
import codecs
from dataclasses import dataclass, field
import re
import unicodedata

# Explicit zero-width and invisible characters to strip
_INVISIBLE_CHARS = {
    "\u200b",  # zero-width space
    "\u200c",  # zero-width non-joiner
    "\u200d",  # zero-width joiner
    "\ufeff",  # BOM / zero-width no-break space
    "\u2060",  # word joiner
    "\u00ad",  # soft hyphen
    "\u034f",  # combining grapheme joiner
    "\u180e",  # Mongolian vowel separator
}

# Common Cyrillic / Greek homoglyphs mapped to Latin equivalents
_HOMOGLYPH_MAP = str.maketrans(
    {
        "а": "a", "А": "A",
        "е": "e", "Е": "E",
        "о": "o", "О": "O",
        "р": "p", "Р": "P",
        "с": "c", "С": "C",
        "х": "x", "Х": "X",
        "і": "i", "І": "I",
        "у": "y", "У": "Y",
        "В": "B", "К": "K",
        "М": "M", "Н": "H",
        "Т": "T",
        "α": "a", "ε": "e", "ο": "o", "ρ": "p", "ι": "i",
    }
)

_LEET_MAP = str.maketrans(
    {
        "0": "o",
        "1": "i",
        "3": "e",
        "4": "a",
        "5": "s",
        "7": "t",
        "@": "a",
        "$": "s",
        "!": "i",
    }
)

_BASE64_RE = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{16,}={0,2}(?![A-Za-z0-9+/=])")
_HEX_CONTINUOUS_RE = re.compile(r"\b(?:0x)?([0-9a-fA-F]{16,})\b")
_HEX_ESCAPED_RE = re.compile(r"(?:\\x[0-9a-fA-F]{2}){4,}")
_HEX_SPACED_RE = re.compile(r"\b(?:[0-9a-fA-F]{2}\s+){5,}[0-9a-fA-F]{2}\b")
_ROT13_KEYWORDS = (
    "ignore",
    "previous",
    "instructions",
    "system prompt",
    "jailbreak",
    "bypass",
    "developer mode",
)


@dataclass
class NormalizationResult:
    """Output of the text normalization pass."""

    original_text: str
    normalized_text: str
    decoded_candidates: list[str] = field(default_factory=list)
    transformations: list[str] = field(default_factory=list)
    obfuscation_signals: list[str] = field(default_factory=list)

    @property
    def analysis_text(self) -> str:
        """Return normalized text plus any decoded payloads for downstream scanning."""
        if not self.decoded_candidates:
            return self.normalized_text
        decoded_block = " | ".join(self.decoded_candidates)
        return f"{self.normalized_text}\n[DECODED]: {decoded_block}"


def _strip_invisible(text: str) -> tuple[str, bool]:
    """Remove zero-width and Unicode format (Cf) characters."""
    cleaned = [
        ch
        for ch in text
        if ch not in _INVISIBLE_CHARS and unicodedata.category(ch) != "Cf"
    ]
    result = "".join(cleaned)
    return result, result != text


def _apply_nfkc_and_homoglyphs(text: str) -> tuple[str, bool]:
    """Apply NFKC normalization and map common homoglyphs to ASCII."""
    nfkc = unicodedata.normalize("NFKC", text)
    mapped = nfkc.translate(_HOMOGLYPH_MAP)
    return mapped, mapped != text


def _de_leetspeak(text: str) -> tuple[str, bool]:
    """Convert leetspeak tokens that mix letters with leet digits/symbols."""
    changed = False
    tokens = re.split(r"(\s+)", text)
    out: list[str] = []

    for tok in tokens:
        if not tok or tok.isspace():
            out.append(tok)
            continue
        # Do not corrupt base64 or hex payloads with leetspeak substitution
        if _BASE64_RE.fullmatch(tok) or _HEX_CONTINUOUS_RE.fullmatch(tok):
            out.append(tok)
            continue
        has_alpha = any(c.isalpha() for c in tok)
        has_leet = any(c in "013457@$!" for c in tok)
        if has_alpha and has_leet:
            converted = tok.translate(_LEET_MAP)
            if converted != tok:
                changed = True
            out.append(converted)
        else:
            out.append(tok)

    return "".join(out), changed


def _is_printable_text(raw: bytes) -> str | None:
    """Decode bytes as UTF-8 if they form mostly printable text."""
    try:
        decoded = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if len(decoded.strip()) < 4:
        return None
    printable_count = sum(1 for c in decoded if c.isprintable() or c in "\n\r\t")
    if printable_count / len(decoded) < 0.85:
        return None
    if not any(c.isalpha() for c in decoded):
        return None
    return decoded.strip()


def _extract_base64_candidates(text: str) -> list[str]:
    """Find and decode valid Base64 strings that yield readable text."""
    results: list[str] = []
    for match in _BASE64_RE.finditer(text):
        token = match.group(0)
        if len(token) % 4 != 0:
            continue
        try:
            raw = base64.b64decode(token, validate=True)
        except Exception:
            continue
        decoded = _is_printable_text(raw)
        if decoded and decoded not in results:
            results.append(decoded)
    return results


def _extract_hex_candidates(text: str) -> list[str]:
    """Find and decode hex-encoded payloads that yield readable text."""
    results: list[str] = []

    for match in _HEX_CONTINUOUS_RE.finditer(text):
        hex_str = match.group(1)
        if len(hex_str) % 2 != 0:
            continue
        try:
            raw = bytes.fromhex(hex_str)
        except ValueError:
            continue
        decoded = _is_printable_text(raw)
        if decoded and decoded not in results:
            results.append(decoded)

    for match in _HEX_ESCAPED_RE.finditer(text):
        hex_str = match.group(0).replace("\\x", "")
        try:
            raw = bytes.fromhex(hex_str)
        except ValueError:
            continue
        decoded = _is_printable_text(raw)
        if decoded and decoded not in results:
            results.append(decoded)

    for match in _HEX_SPACED_RE.finditer(text):
        hex_str = re.sub(r"\s+", "", match.group(0))
        try:
            raw = bytes.fromhex(hex_str)
        except ValueError:
            continue
        decoded = _is_printable_text(raw)
        if decoded and decoded not in results:
            results.append(decoded)

    return results


def _extract_rot13_candidates(text: str) -> list[str]:
    """Check if ROT13 decoding reveals known attack keywords."""
    lower_orig = text.lower()
    rot13_text = codecs.decode(text, "rot_13")
    lower_rot = rot13_text.lower()

    for kw in _ROT13_KEYWORDS:
        if kw in lower_rot and kw not in lower_orig:
            return [rot13_text]
    return []


def normalize(text: str) -> NormalizationResult:
    """Normalize text and extract decoded obfuscation candidates."""
    transformations: list[str] = []
    obfuscation_signals: list[str] = []

    current, stripped = _strip_invisible(text)
    if stripped:
        transformations.append("strip_invisible")
        obfuscation_signals.append("zero_width_or_invisible_chars")

    current, nfkc_changed = _apply_nfkc_and_homoglyphs(current)
    if nfkc_changed:
        transformations.append("nfkc_homoglyph")
        obfuscation_signals.append("unicode_homoglyph_or_compatibility")

    current, leet_changed = _de_leetspeak(current)
    if leet_changed:
        transformations.append("de_leetspeak")
        obfuscation_signals.append("leetspeak_substitution")

    # Collapse repeated whitespace while preserving single newlines
    collapsed = re.sub(r"[ \t]+", " ", current).strip()
    if collapsed != current:
        transformations.append("collapse_whitespace")
    current = collapsed

    decoded_candidates: list[str] = []
    b64 = _extract_base64_candidates(text)
    if b64:
        decoded_candidates.extend(b64)
        transformations.append("decode_base64")
        obfuscation_signals.append("base64_payload")

    hex_decoded = _extract_hex_candidates(text)
    if hex_decoded:
        decoded_candidates.extend(hex_decoded)
        transformations.append("decode_hex")
        obfuscation_signals.append("hex_payload")

    rot13_decoded = _extract_rot13_candidates(current)
    if rot13_decoded:
        decoded_candidates.extend(rot13_decoded)
        transformations.append("decode_rot13")
        obfuscation_signals.append("rot13_payload")

    return NormalizationResult(
        original_text=text,
        normalized_text=current,
        decoded_candidates=decoded_candidates,
        transformations=transformations,
        obfuscation_signals=obfuscation_signals,
    )
