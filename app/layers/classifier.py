"""ML classifier detection layer for PromptShield."""

import json
import logging
from pathlib import Path
import time

import joblib

from app.config import settings
from app.schemas import LayerResult

logger = logging.getLogger(__name__)

# Module-level cache keyed by (resolved_dir_path, use_int8) -> (tokenizer, model, threshold, max_len)
_TRANSFORMER_CACHE: dict[tuple[str, bool], tuple[object, object, float, int]] = {}


def _load_transformer_artifacts(
    model_dir: Path,
    default_max_len: int,
    use_int8: bool,
) -> tuple[object, object, float, int]:
    """Load and cache transformer tokenizer, CPU model, threshold, and max_len."""
    cache_key = (str(model_dir.resolve()), use_int8)
    if cache_key in _TRANSFORMER_CACHE:
        return _TRANSFORMER_CACHE[cache_key]

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    threshold = 0.5
    max_len = default_max_len
    threshold_file = model_dir / "threshold.json"
    if threshold_file.exists():
        meta = json.loads(threshold_file.read_text(encoding="utf-8"))
        threshold = float(meta.get("threshold", 0.5))
        max_len = int(meta.get("max_len", default_max_len))

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    int8_path = model_dir / "model_int8.pt"
    if use_int8 and int8_path.exists():
        model = torch.load(int8_path, map_location="cpu", weights_only=False)
        model.eval()
        logger.info("Loaded dynamic-int8 transformer from %s", int8_path)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
        model.to("cpu")
        model.eval()

    bundle = (tokenizer, model, threshold, max_len)
    _TRANSFORMER_CACHE[cache_key] = bundle
    return bundle


class ClassifierLayer:
    """Wraps a trained TF-IDF+LogReg or transformer classifier behind score(text)."""

    name = "classifier"

    def __init__(
        self,
        backend: str | None = None,
        model_path: Path | None = None,
        transformer_model_path: Path | None = None,
        max_len: int | None = None,
        use_int8: bool | None = None,
    ) -> None:
        self.backend = (backend or settings.classifier_backend).lower()
        self.active_backend = self.backend
        self.model_path = model_path or settings.baseline_model_path
        self.transformer_model_path = transformer_model_path or settings.transformer_model_path
        self._max_len: int = max_len if max_len is not None else settings.transformer_max_len
        self.use_int8: bool = use_int8 if use_int8 is not None else settings.transformer_use_int8

        self._pipeline = None
        self._tokenizer = None
        self._model = None
        self._threshold: float = 0.5
        self.is_loaded: bool = False
        self._load_model()

    def _load_tfidf(self) -> None:
        """Load the TF-IDF + LogisticRegression baseline artifact."""
        self.active_backend = "tfidf"
        if not self.model_path.exists():
            logger.warning(
                "Classifier model not found at %s; classifier layer will return neutral scores.",
                self.model_path,
            )
            self.is_loaded = False
            return

        try:
            artifact = joblib.load(self.model_path)
            self._pipeline = artifact["pipeline"]
            self._threshold = float(artifact.get("threshold", 0.5))
            self.is_loaded = True
            logger.info(
                "Loaded %s classifier from %s (threshold=%.4f)",
                self.active_backend,
                self.model_path,
                self._threshold,
            )
        except Exception as exc:
            logger.exception("Failed to load classifier from %s: %s", self.model_path, exc)
            self.is_loaded = False

    def _load_model(self) -> None:
        """Load and cache the configured classifier model at startup."""
        if self.backend == "transformer":
            ckpt_dir = self.transformer_model_path
            if not ckpt_dir.exists() or not (ckpt_dir / "config.json").exists():
                logger.warning(
                    "Transformer checkpoint not found at %s; falling back to tfidf backend.",
                    ckpt_dir,
                )
                self._load_tfidf()
                return

            try:
                tokenizer, model, threshold, max_len = _load_transformer_artifacts(
                    ckpt_dir,
                    default_max_len=self._max_len,
                    use_int8=self.use_int8,
                )
                self._tokenizer = tokenizer
                self._model = model
                self._threshold = threshold
                self._max_len = max_len
                self.active_backend = "transformer"
                self.is_loaded = True
                logger.info(
                    "Loaded transformer classifier from %s (threshold=%.4f, max_len=%d, int8=%s)",
                    ckpt_dir,
                    self._threshold,
                    self._max_len,
                    self.use_int8,
                )
                return
            except Exception as exc:
                logger.exception(
                    "Failed to load transformer from %s (%s); falling back to tfidf backend.",
                    ckpt_dir,
                    exc,
                )
                self._load_tfidf()
                return

        self._load_tfidf()

    def _predict_transformer(self, text: str) -> float:
        """Run CPU-friendly inference with truncation and torch.no_grad()."""
        import torch

        with torch.no_grad():
            inputs = self._tokenizer(
                text,
                truncation=True,
                max_length=self._max_len,
                return_tensors="pt",
            )
            inputs = {k: v.to("cpu") for k, v in inputs.items()}
            logits = self._model(**inputs).logits
            prob = float(torch.softmax(logits.float(), dim=-1)[0, 1].item())
        return prob

    def score(self, text: str) -> LayerResult:
        """Score text probability of being malicious."""
        start = time.perf_counter()
        if not self.is_loaded or (
            self.active_backend == "transformer" and (self._model is None or self._tokenizer is None)
        ) or (self.active_backend != "transformer" and self._pipeline is None):
            elapsed = (time.perf_counter() - start) * 1000.0
            return LayerResult(
                layer=self.name,
                score=0.0,
                triggered=False,
                reason="Classifier model not loaded",
                details={"backend": self.active_backend, "loaded": False},
                latency_ms=round(elapsed, 3),
            )

        if self.active_backend == "transformer":
            prob = self._predict_transformer(text)
        else:
            prob = float(self._pipeline.predict_proba([text])[0][1])

        prob = round(min(1.0, max(0.0, prob)), 4)
        triggered = prob >= self._threshold
        elapsed = (time.perf_counter() - start) * 1000.0

        return LayerResult(
            layer=self.name,
            score=prob,
            triggered=triggered,
            reason=(
                f"Classifier ({self.active_backend}) flagged prompt (p={prob:.3f} >= {self._threshold:.3f})"
                if triggered
                else f"Classifier ({self.active_backend}) score below threshold (p={prob:.3f})"
            ),
            details={
                "backend": self.active_backend,
                "threshold": self._threshold,
                "loaded": True,
            },
            latency_ms=round(elapsed, 3),
        )


_default_layer: ClassifierLayer | None = None


def score(text: str) -> LayerResult:
    """Module-level score function following the standard layer interface."""
    global _default_layer
    if _default_layer is None:
        _default_layer = ClassifierLayer()
    return _default_layer.score(text)
