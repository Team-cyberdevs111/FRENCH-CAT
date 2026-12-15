"""Centralized configuration for PromptShield."""

from dataclasses import dataclass, field
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class LayerWeights:
    """Weights used to fuse scores across detection layers."""

    rules: float = float(os.getenv("WEIGHT_RULES", "0.0"))
    classifier: float = float(os.getenv("WEIGHT_CLASSIFIER", "0.40"))
    similarity: float = float(os.getenv("WEIGHT_SIMILARITY", "0.60"))


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    app_name: str = "PromptShield"
    version: str = "0.1.0"
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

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

    classifier_backend: str = os.getenv("CLASSIFIER_BACKEND", "tfidf")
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
            for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:8501,http://localhost:3000").split(",")
            if o.strip()
        ]
    )

    models_dir: Path = BASE_DIR / os.getenv("MODELS_DIR", "models")
    baseline_model_path: Path = BASE_DIR / os.getenv("MODELS_DIR", "models") / "baseline.joblib"
    transformer_model_path: Path = BASE_DIR / os.getenv("MODELS_DIR", "models") / "transformer"
    attack_index_path: Path = BASE_DIR / os.getenv("MODELS_DIR", "models") / "attack.index"
    attack_meta_path: Path = BASE_DIR / os.getenv("MODELS_DIR", "models") / "attack_meta.json"
    benign_index_path: Path = BASE_DIR / os.getenv("MODELS_DIR", "models") / "benign.index"

    @property
    def borderline_band(self) -> tuple[float, float]:
        """Return the (t1, t2) borderline score range."""
        return (self.t1, self.t2)


settings = Settings()
