"""Pydantic models for PromptShield API and detection layers."""

from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator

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

    prompt: str = Field(..., min_length=1, max_length=16000, description="User prompt to scan for injection or jailbreak.")
    project_id: str | None = None
    environment: Literal["production", "staging", "development"] = "production"
    source: Literal["playground", "scanner", "simulator", "assistant"] = "scanner"


class ScanResponse(BaseModel):
    """Response payload for POST /scan."""

    verdict: Verdict
    risk_score: float = Field(ge=0.0, le=1.0)
    layer_scores: dict[str, float]
    layer_triggered: str
    classifier_backend: str | None = None
    reason: str
    normalized_prompt: str
    latency_ms: dict[str, float]


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    status: str
    version: str
    layers_loaded: list[str]
    models: dict[str, Any] = Field(default_factory=dict)


class ChatHistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=16000)


class ChatRequest(BaseModel):
    """Request payload for POST /chat."""

    message: str = Field(..., min_length=1, max_length=16000, description="User chat message.")
    conversation_id: str | None = None
    project_id: str | None = None
    history: list[ChatHistoryMessage] = Field(default_factory=list, max_length=40)
    firewall_enabled: bool = Field(
        default=True,
        description="Retained for compatibility; security checks cannot be disabled.",
    )

    @field_validator("message")
    @classmethod
    def reject_blank_message(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Chat message cannot be empty.")
        return value


class ChatResponse(BaseModel):
    """Response payload for POST /chat."""

    reply: str
    verdict: Verdict
    risk_score: float = Field(ge=0.0, le=1.0)
    layer_scores: dict[str, float]
    layer_triggered: str
    classifier_backend: str | None = None
    reason: str
    latency_ms: dict[str, float]
    output_guard: dict[str, Any]
    firewall_enabled: bool
    conversation_id: str | None = None


class RegisterRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=12, max_length=256)
    organization: str | None = Field(default=None, max_length=160)


class VerifyEmailRequest(BaseModel):
    email: str
    code: str = Field(pattern=r"^\d{6}$")


class LoginRequest(BaseModel):
    email: str
    password: str = Field(min_length=1, max_length=256)


class ForgotPasswordRequest(BaseModel):
    email: str


class ResetPasswordRequest(BaseModel):
    email: str
    code: str = Field(pattern=r"^\d{6}$")
    new_password: str = Field(min_length=12, max_length=256)


class ProfileUpdateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    organization: str = Field(min_length=1, max_length=160)
    role: str = Field(min_length=1, max_length=80)


class ProjectRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=1000)
    environment: Literal["production", "staging", "development"] = "production"
    provider: str = Field(default="", max_length=120)
    status: Literal["active", "paused"] = "active"
    policy_preset: Literal["strict", "balanced", "audit"] = "strict"


class PolicyRequest(BaseModel):
    project_id: str
    name: str = Field(min_length=1, max_length=120)
    block_threshold: float = Field(ge=40, le=95)
    review_threshold: float = Field(ge=15, le=60)
    options: dict[str, bool | str] = Field(default_factory=dict)


class ApiKeyRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    project_id: str
    environment: Literal["production", "staging", "development"]
    permissions: list[Literal["scan", "chat", "output_guard", "admin"]]
    expiry_days: int = Field(default=180, ge=1, le=365)


class ContactRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    email: str = Field(min_length=3, max_length=320)
    topic: str = Field(min_length=1, max_length=120)
    message: str = Field(min_length=10, max_length=5000)
    website: str = Field(default="", max_length=200)


class ConversationCreateRequest(BaseModel):
    title: str = Field(min_length=1, max_length=160)


class CheckoutRequest(BaseModel):
    plan: Literal["plus_monthly", "plus_annual"]


class OutputGuardRequest(BaseModel):
    text: str = Field(min_length=1, max_length=16000)


