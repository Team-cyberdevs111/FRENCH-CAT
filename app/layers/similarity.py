"""Semantic similarity detection layer using SentenceTransformer + FAISS."""

from collections import OrderedDict
import hashlib
import json
import logging
from pathlib import Path
import time

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import settings
from app.schemas import LayerResult

logger = logging.getLogger(__name__)


class SimilarityLayer:
    """FAISS cosine-similarity layer comparing prompts against known attacks and benign examples.

    Contrastive scoring formula:
        score = clip(sim_attack_top1 - sim_benign_top1 + 0.5, 0.0, 1.0)
    Subtracting the nearest benign similarity suppresses false positives on
    tricky-benign prompts (e.g. security questions) that share vocabulary with
    attacks but sit closer to benign prompts in embedding space.
    """

    name = "similarity"

    def __init__(
        self,
        model_name: str | None = None,
        attack_index_path: Path | None = None,
        attack_meta_path: Path | None = None,
        benign_index_path: Path | None = None,
        threshold: float | None = None,
        cache_size: int | None = None,
    ) -> None:
        self.model_name = model_name or settings.embedding_model
        self.attack_index_path = attack_index_path or settings.attack_index_path
        self.attack_meta_path = attack_meta_path or settings.attack_meta_path
        self.benign_index_path = benign_index_path or settings.benign_index_path
        self._threshold = threshold if threshold is not None else settings.similarity_threshold
        self._cache_size = cache_size if cache_size is not None else settings.similarity_cache_size
        self._cache: OrderedDict[str, LayerResult] = OrderedDict()

        self._model: SentenceTransformer | None = None
        self._attack_index: faiss.Index | None = None
        self._benign_index: faiss.Index | None = None
        self._attack_items: list[dict] = []
        self.is_loaded: bool = False
        self._load()

    def _load(self) -> None:
        """Load embedding model and FAISS indices at startup."""
        if not self.attack_index_path.exists() or not self.attack_meta_path.exists():
            logger.warning(
                "Similarity index not found at %s; similarity layer will return neutral scores.",
                self.attack_index_path,
            )
            self.is_loaded = False
            return

        try:
            meta = json.loads(self.attack_meta_path.read_text(encoding="utf-8"))
            self._attack_items = meta.get("items", [])
            self._attack_index = faiss.read_index(str(self.attack_index_path))
            if self.benign_index_path.exists():
                self._benign_index = faiss.read_index(str(self.benign_index_path))
            self._model = SentenceTransformer(self.model_name)
            self.is_loaded = True
            logger.info(
                "Loaded similarity layer (%s, attack=%d, benign=%d)",
                self.model_name,
                self._attack_index.ntotal,
                self._benign_index.ntotal if self._benign_index is not None else 0,
            )
        except Exception as exc:
            logger.exception("Failed to load similarity layer: %s", exc)
            self.is_loaded = False

    def score_batch(self, texts: list[str], batch_size: int = 64) -> list[LayerResult]:
        """Score a batch of texts in one embedding pass."""
        if not texts:
            return []

        start = time.perf_counter()
        if not self.is_loaded or self._model is None or self._attack_index is None:
            elapsed = (time.perf_counter() - start) * 1000.0
            per_item = round(elapsed / len(texts), 3)
            return [
                LayerResult(
                    layer=self.name,
                    score=0.0,
                    triggered=False,
                    reason="Similarity index or model not loaded",
                    details={"loaded": False},
                    latency_ms=per_item,
                )
                for _ in texts
            ]

        embs = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)

        d_att, i_att = self._attack_index.search(embs, 1)
        if self._benign_index is not None and self._benign_index.ntotal > 0:
            k_ben = min(5, self._benign_index.ntotal)
            d_ben, _ = self._benign_index.search(embs, k_ben)
            ben_top1 = d_ben[:, 0]
            ben_mean5 = d_ben.mean(axis=1)
        else:
            ben_top1 = np.zeros(len(texts), dtype=np.float32)
            ben_mean5 = np.zeros(len(texts), dtype=np.float32)

        total_ms = (time.perf_counter() - start) * 1000.0
        per_item_ms = round(total_ms / len(texts), 3)

        results: list[LayerResult] = []
        for idx in range(len(texts)):
            sim_att = float(d_att[idx, 0])
            sim_ben = float(ben_top1[idx])
            sim_ben_5 = float(ben_mean5[idx])
            match_i = int(i_att[idx, 0])

            raw_score = sim_att - sim_ben + 0.5
            score_val = round(float(np.clip(raw_score, 0.0, 1.0)), 4)
            triggered = score_val >= self._threshold

            if 0 <= match_i < len(self._attack_items):
                item = self._attack_items[match_i]
                src = item.get("source", "unknown")
                snippet = item.get("text", "")[:80].replace("\n", " ")
            else:
                src = "unknown"
                snippet = ""

            reason = (
                f"Nearest attack [{src}] (sim_att={sim_att:.3f}, sim_ben={sim_ben:.3f}): \"{snippet}...\""
                if triggered
                else f"Contrastive similarity below threshold (sim_att={sim_att:.3f}, sim_ben={sim_ben:.3f})"
            )

            results.append(
                LayerResult(
                    layer=self.name,
                    score=score_val,
                    triggered=triggered,
                    reason=reason,
                    details={
                        "sim_attack_top1": round(sim_att, 4),
                        "sim_benign_top1": round(sim_ben, 4),
                        "sim_benign_mean5": round(sim_ben_5, 4),
                        "matched_source": src,
                        "loaded": True,
                    },
                    latency_ms=per_item_ms,
                )
            )
        return results

    def _cache_key(self, text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def score(self, text: str) -> LayerResult:
        """Score a single prompt with an LRU cache keyed by normalized text hash."""
        start = time.perf_counter()
        key = self._cache_key(text)
        if key in self._cache:
            self._cache.move_to_end(key)
            cached = self._cache[key]
            elapsed = round((time.perf_counter() - start) * 1000.0, 3)
            return cached.model_copy(
                update={
                    "latency_ms": elapsed,
                    "details": {**cached.details, "cache_hit": True},
                }
            )

        res = self.score_batch([text])[0]
        if self._cache_size > 0 and self.is_loaded:
            self._cache[key] = res
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return res


_default_layer: SimilarityLayer | None = None


def score(text: str) -> LayerResult:
    """Module-level score function following the standard layer interface."""
    global _default_layer
    if _default_layer is None:
        _default_layer = SimilarityLayer()
    return _default_layer.score(text)
