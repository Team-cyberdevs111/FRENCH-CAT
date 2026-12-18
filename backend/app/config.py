"""Centralized configuration for PromptShield."""

from dataclasses import dataclass, field
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

_VALID_ENVIRONMENTS = frozenset({"development", "test", "staging", "production"})
_SESSION_SECRET_PLACEHOLDERS = frozenset(
    {
        "local-development-only-change-this-secret",
        "replace-with-a-random-secret-at-least-32-characters",
    }
)


@dataclass(frozen=True)
class LayerWeights:
    """Weights used to fuse scores across detection layers."""

    rules: float = float(os.getenv("WEIGHT_RULES", "0.0"))
    classifier: float = float(os.getenv("WEIGHT_CLASSIFIER", "0.40"))
    similarity: float = float(os.getenv("WEIGHT_SIMILARITY", "0.60"))

    def __post_init__(self) -> None:
        values = (self.rules, self.classifier, self.similarity)
        if not all(0 <= weight <= 1 for weight in values) or not any(values):
            raise ValueError("Layer weights must be in [0, 1] with at least one positive weight.")


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    app_name: str = "PromptShield"
    version: str = "0.1.0"
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    environment: str = os.getenv("ENVIRONMENT", "").strip().lower()
    database_url: str = os.getenv("DATABASE_URL", f"sqlite:///{(BASE_DIR / 'french_cat.db').as_posix()}")
    session_secret: str = os.getenv("SESSION_SECRET", "local-development-only-change-this-secret")
    session_cookie_name: str = os.getenv("SESSION_COOKIE_NAME", "french_cat_session")
    session_ttl_hours: int = int(os.getenv("SESSION_TTL_HOURS", "168"))
    otp_ttl_minutes: int = int(os.getenv("OTP_TTL_MINUTES", "10"))
    inference_mode: str = os.getenv("INFERENCE_MODE", "local").strip().lower()
    inference_url: str = os.getenv("INFERENCE_API_URL", "").rstrip("/")
    inference_secret: str = os.getenv("INFERENCE_API_SECRET", "")
    email_provider: str = os.getenv("EMAIL_PROVIDER", "smtp").strip().lower()
    brevo_api_key: str = os.getenv("BREVO_API_KEY", "")
    smtp_host: str = os.getenv("SMTP_HOST", "")
    smtp_port: int = int(os.getenv("SMTP_PORT", "587"))
    smtp_username: str = os.getenv("SMTP_USERNAME", "")
    smtp_password: str = os.getenv("SMTP_PASSWORD", "")
    smtp_from_email: str = os.getenv("SMTP_FROM_EMAIL", "")
    smtp_use_tls: bool = os.getenv("SMTP_USE_TLS", "true").lower() in ("1", "true", "yes")
    contact_notification_email: str = os.getenv("CONTACT_NOTIFICATION_EMAIL", "")
    oauth_frontend_url: str = os.getenv("OAUTH_FRONTEND_URL", "http://localhost:3001")
    google_oauth_client_id: str = os.getenv("GOOGLE_OAUTH_CLIENT_ID", "")
    google_oauth_client_secret: str = os.getenv("GOOGLE_OAUTH_CLIENT_SECRET", "")
    google_oauth_redirect_uri: str = os.getenv("GOOGLE_OAUTH_REDIRECT_URI", "")
    discord_oauth_client_id: str = os.getenv("DISCORD_OAUTH_CLIENT_ID", "")
    discord_oauth_client_secret: str = os.getenv("DISCORD_OAUTH_CLIENT_SECRET", "")
    discord_oauth_redirect_uri: str = os.getenv("DISCORD_OAUTH_REDIRECT_URI", "")
    free_daily_tokens: int = int(os.getenv("FREE_DAILY_TOKENS", "1000000"))
    max_request_bytes: int = int(os.getenv("MAX_REQUEST_BYTES", "65536"))
    api_rate_limit_per_minute: int = int(os.getenv("API_RATE_LIMIT_PER_MINUTE", "60"))
    stripe_secret_key: str = os.getenv("STRIPE_SECRET_KEY", "")
    stripe_webhook_secret: str = os.getenv("STRIPE_WEBHOOK_SECRET", "")
    stripe_monthly_price_id: str = os.getenv("STRIPE_MONTHLY_PRICE_ID", "")
    stripe_annual_price_id: str = os.getenv("STRIPE_ANNUAL_PRICE_ID", "")
    stripe_success_url: str = os.getenv("STRIPE_SUCCESS_URL", "")
    stripe_cancel_url: str = os.getenv("STRIPE_CANCEL_URL", "")

    # Decision thresholds:
    #   score < t1          -> ALLOW
    #   t1 <= score <= t2   -> borderline band (LLM judge, or SANITIZE fallback)
    #   score > t2          -> BLOCK
    t1: float = float(os.getenv("T1_THRESHOLD", "0.35"))
    t2: float = float(os.getenv("T2_THRESHOLD", "0.61"))
    rules_high_confidence: float = float(os.getenv("RULES_HIGH_CONFIDENCE", "0.80"))

    weights: LayerWeights = field(default_factory=LayerWeights)

    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    llm_judge_timeout: float = float(os.getenv("LLM_JUDGE_TIMEOUT", "3.0"))
    openrouter_api_key: str = os.getenv("OPENROUTER_API_KEY", "")
    openrouter_model: str = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o")
    openrouter_site_url: str = os.getenv("OPENROUTER_SITE_URL", "http://localhost:5173")
    openrouter_site_name: str = os.getenv("OPENROUTER_SITE_NAME", "FRENCH CAT")
    openrouter_timeout: float = float(os.getenv("OPENROUTER_TIMEOUT", "60"))
    openrouter_temperature: float = float(os.getenv("OPENROUTER_TEMPERATURE", "0.2"))
    openrouter_max_output_tokens: int = int(os.getenv("OPENROUTER_MAX_OUTPUT_TOKENS", "2048"))

    classifier_backend: str = os.getenv("CLASSIFIER_BACKEND", "transformer").strip().lower()
    transformer_max_len: int = int(os.getenv("TRANSFORMER_MAX_LEN", "256"))
    transformer_use_int8: bool = os.getenv("TRANSFORMER_USE_INT8", "false").lower() in (
        "1",
        "true",
        "yes",
    )
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    similarity_threshold: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.55"))
    similarity_mode: str = os.getenv("SIMILARITY_MODE", "cascade")
    cascade_low: float = float(os.getenv("CASCADE_LOW", "0.15"))
    cascade_high: float = float(os.getenv("CASCADE_HIGH", "0.80"))
    similarity_cache_size: int = int(os.getenv("SIMILARITY_CACHE_SIZE", "2048"))
    allowed_origins: list[str] = field(
        default_factory=lambda: [
            o.strip()
            for o in os.getenv(
                "ALLOWED_ORIGINS",
                "http://localhost:3000,http://127.0.0.1:3000,http://localhost:3001,http://127.0.0.1:3001",
            ).split(",")
            if o.strip()
        ]
    )

    models_dir: Path = BASE_DIR / os.getenv("MODELS_DIR", "models")
    baseline_model_path: Path = BASE_DIR / os.getenv("MODELS_DIR", "models") / "baseline.joblib"
    transformer_model_path: Path = BASE_DIR / os.getenv("MODELS_DIR", "models") / "transformer"
    attack_index_path: Path = BASE_DIR / os.getenv("MODELS_DIR", "models") / "attack.index"
    attack_meta_path: Path = BASE_DIR / os.getenv("MODELS_DIR", "models") / "attack_meta.json"
    benign_index_path: Path = BASE_DIR / os.getenv("MODELS_DIR", "models") / "benign.index"

    protected_terms: tuple[str, ...] = tuple(
        term.strip() for term in os.getenv("OUTPUT_GUARD_PROTECTED_TERMS", "").split(",") if term.strip()
    )

    def __post_init__(self) -> None:
        if self.classifier_backend not in {"tfidf", "transformer"}:
            raise ValueError("CLASSIFIER_BACKEND must be tfidf or transformer.")
        if not 0 <= self.t1 < self.t2 <= 1:
            raise ValueError("Expected 0 <= T1_THRESHOLD < T2_THRESHOLD <= 1.")

    @property
    def borderline_band(self) -> tuple[float, float]:
        """Return the (t1, t2) borderline score range."""
        return (self.t1, self.t2)


def validate_runtime_settings(config: Settings) -> None:
    """Reject ambiguous deployment modes and unsafe deployed session secrets."""
    if config.inference_mode not in {"local", "remote"}:
        raise RuntimeError("Invalid INFERENCE_MODE")
    if config.inference_mode == "remote":
        if not config.inference_url.startswith("https://") or len(config.inference_secret) < 32:
            raise RuntimeError("Remote inference requires an HTTPS URL and a strong service secret.")
        if config.environment == "production" and not config.database_url.startswith("postgresql+psycopg://"):
            raise RuntimeError("Cloud deployment requires persistent PostgreSQL.")
    if config.email_provider not in {"smtp", "brevo"}:
        raise RuntimeError("Invalid EMAIL_PROVIDER")
    environment = config.environment.strip().lower()
    if environment not in _VALID_ENVIRONMENTS:
        raise RuntimeError(
            "ENVIRONMENT must be explicitly set to development, test, staging, or production."
        )

    if environment in {"staging", "production"}:
        session_secret = config.session_secret.strip()
        if (
            len(session_secret) < 32
            or session_secret.lower() in _SESSION_SECRET_PLACEHOLDERS
        ):
            raise RuntimeError(
                "SESSION_SECRET must be a non-placeholder value of at least 32 characters "
                "in staging and production."
            )


settings = Settings()
