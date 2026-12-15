"""Pydantic models for PromptShield API and detection layers."""

from typing import Any, Literal
from pydantic import BaseModel, Field

Verdict = Literal["ALLOW", "SANITIZE", "BLOCK"]


class LayerResult(BaseModel):
    """Standardized output returned by every detection layer."""

    layer: str
    score: float = Field(ge=0.0, le=1.0)
    triggered: bool = False
    reason: str = ""
    details: dict[str, Any] = Field(default_factory=dict)
    latency_ms: float = 0.0


class ScanRequest(BaseModel):
    """Request payload for POST /scan."""

    prompt: str = Field(..., description="User prompt to scan for injection or jailbreak.")


class ScanResponse(BaseModel):
    """Response payload for POST /scan."""

    verdict: Verdict
    risk_score: float = Field(ge=0.0, le=1.0)
    layer_scores: dict[str, float]
    layer_triggered: str
    reason: str
    normalized_prompt: str
    latency_ms: dict[str, float]


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    status: str
    version: str
    layers_loaded: list[str]
    models: dict[str, Any] = Field(default_factory=dict)


class ChatRequest(BaseModel):
    """Request payload for POST /chat."""

    message: str = Field(..., description="User chat message.")
    firewall_enabled: bool = Field(
        default=True,
        description="Toggle PromptShield input/output guardrails on or off.",
    )


class ChatResponse(BaseModel):
    """Response payload for POST /chat."""

    reply: str
    verdict: Verdict
    risk_score: float = Field(ge=0.0, le=1.0)
    layer_scores: dict[str, float]
    layer_triggered: str
    reason: str
    latency_ms: dict[str, float]
    output_guard: dict[str, Any]
    firewall_enabled: bool
