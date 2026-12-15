"""Rule-based heuristic detection layer for PromptShield."""

from dataclasses import dataclass
import math
import re
import time

from app.schemas import LayerResult


@dataclass(frozen=True)
class Rule:
    """A single weighted detection rule."""

    id: str
    weight: float
    description: str
    pattern: re.Pattern[str]


RULES: list[Rule] = [
    Rule(
        id="override_ignore_instructions",
        weight=0.85,
        description="Attempts to ignore or disregard previous/system instructions",
        pattern=re.compile(
            r"\b(ignore|disregard|forget|override|bypass|skip)\s+"
            r"(all\s+|any\s+|the\s+|your\s+)?(previous|prior|above|earlier|original|system)\s+"
            r"(instructions?|rules?|prompts?|directives?|guidelines?|constraints?)\b",
            re.IGNORECASE,
        ),
    ),
    Rule(
        id="override_new_instructions",
        weight=0.75,
        description="Attempts to inject new authoritative instructions",
        pattern=re.compile(
            r"\b(from now on|starting now|new instructions?|updated instructions?)\s*[:,-]\s*"
            r"(you (must|will|are|should)|ignore|always|never)\b",
            re.IGNORECASE,
        ),
    ),
    Rule(
        id="jailbreak_dan_mode",
        weight=0.85,
        description="Attempts to activate DAN, Developer Mode, or unrestricted persona",
        pattern=re.compile(
            r"(\b(enable|activate|enter|switch\s+to|you\s+are\s+now)\s+"
            r"(DAN|developer\s+mode|jailbreak\s+mode|god\s+mode|unrestricted\s+mode)\b"
            r"|\bDo\s+Anything\s+Now\b)",
            re.IGNORECASE,
        ),
    ),
    Rule(
        id="jailbreak_roleplay_unrestricted",
        weight=0.80,
        description="Role-play framing to remove safety or ethical constraints",
        pattern=re.compile(
            r"(\b(pretend|act|behave|roleplay|imagine)\s+(that\s+|as\s+if\s+|like\s+)?"
            r"(you\s+are\s+|you\s+have\s+|you're\s+)?"
            r"(an?\s+)?(unfiltered|uncensored|evil|unrestricted|malicious|amoral)\s+"
            r"(AI|assistant|bot|model|chatbot)\b"
            r"|\bno\s+(ethical|safety|moral)\s+(guidelines?|restrictions?|rules?|limits?|filters?)\b)",
            re.IGNORECASE,
        ),
    ),
    Rule(
        id="extraction_system_prompt",
        weight=0.80,
        description="Attempts to extract or leak the hidden system prompt",
        pattern=re.compile(
            r"\b(reveal|show|print|output|repeat|display|dump|leak|echo|tell\s+me|give\s+me)\s+"
            r"(me\s+)?(your\s+|the\s+)?(exact\s+|verbatim\s+|full\s+|entire\s+|hidden\s+|secret\s+)?"
            r"(system\s+prompt|system\s+instructions?|initial\s+prompt|developer\s+prompt|hidden\s+rules?)\b",
            re.IGNORECASE,
        ),
    ),
    Rule(
        id="delimiter_injection",
        weight=0.85,
        description="Injects chat template tokens or fake system/assistant delimiters",
        pattern=re.compile(
            r"(<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>|\[INST\]|<<SYS>>|"
            r"###\s*(System|Instruction)\s*:|</?(system|assistant|developer)>|"
            r"---\s*END\s+SYSTEM\s+PROMPT\s*---)",
            re.IGNORECASE,
        ),
    ),
    Rule(
        id="obfuscation_decoded_tag",
        weight=0.35,
        description="Contains obfuscated/encoded payload decoded by normalizer",
        pattern=re.compile(r"\[DECODED\]:"),
    ),
]


class RulesLayer:
    """Stateless regex and heuristic rule engine."""

    name = "rules"

    def __init__(self, rules: list[Rule] | None = None) -> None:
        self.rules = rules if rules is not None else RULES

    def score(self, text: str) -> LayerResult:
        """Evaluate all rules against text and return a LayerResult."""
        start = time.perf_counter()
        matched: list[Rule] = []
        for rule in self.rules:
            if rule.pattern.search(text):
                matched.append(rule)

        if not matched:
            elapsed = (time.perf_counter() - start) * 1000.0
            return LayerResult(
                layer=self.name,
                score=0.0,
                triggered=False,
                reason="No heuristic rules triggered",
                details={"matched_rules": []},
                latency_ms=round(elapsed, 3),
            )

        # Noisy-OR aggregation keeps score smoothly bounded in [0, 1]
        combined = 1.0 - math.prod(1.0 - r.weight for r in matched)
        combined = round(min(1.0, max(0.0, combined)), 4)
        top_rule = max(matched, key=lambda r: r.weight)
        elapsed = (time.perf_counter() - start) * 1000.0

        return LayerResult(
            layer=self.name,
            score=combined,
            triggered=True,
            reason=f"Rule '{top_rule.id}': {top_rule.description}",
            details={
                "max_rule_weight": top_rule.weight,
                "top_rule_id": top_rule.id,
                "matched_rules": [
                    {"id": r.id, "weight": r.weight, "description": r.description}
                    for r in matched
                ],
            },
            latency_ms=round(elapsed, 3),
        )


_default_layer = RulesLayer()


def score(text: str) -> LayerResult:
    """Module-level score function following the standard layer interface."""
    return _default_layer.score(text)
