"""Pipeline orchestrating PromptShield detection layers, cascade, fusion, and LLM judge."""

import logging
import time

from app.config import Settings, settings
from app.layers.classifier import ClassifierLayer
from app.layers.llm_judge import LLMJudge
from app.layers.normalizer import NormalizationResult, normalize
from app.layers.rules import RulesLayer
from app.layers.similarity import SimilarityLayer
from app.schemas import LayerResult, ScanResponse, Verdict

logger = logging.getLogger(__name__)


class PromptShieldPipeline:
    """Orchestrates normalization, detection layers, score fusion, and verdicting."""

    def __init__(
        self,
        cfg: Settings = settings,
        llm_judge: LLMJudge | None = None,
        use_judge: bool = True,
    ) -> None:
        self.cfg = cfg
        self.use_judge = use_judge
        self.rules_layer = RulesLayer()
        self.classifier_layer = ClassifierLayer(
            backend=cfg.classifier_backend,
            model_path=cfg.baseline_model_path,
            transformer_model_path=cfg.transformer_model_path,
            max_len=cfg.transformer_max_len,
            use_int8=cfg.transformer_use_int8,
        )
        self.similarity_layer = SimilarityLayer(
            model_name=cfg.embedding_model,
            attack_index_path=cfg.attack_index_path,
            attack_meta_path=cfg.attack_meta_path,
            benign_index_path=cfg.benign_index_path,
            threshold=cfg.similarity_threshold,
            cache_size=cfg.similarity_cache_size,
        )
        self.llm_judge = llm_judge if llm_judge is not None else LLMJudge(
            api_key=cfg.groq_api_key,
            model=cfg.groq_model,
            timeout=cfg.llm_judge_timeout,
        )
        self.loaded_layers: list[str] = ["normalizer", "rules"]
        if self.classifier_layer.is_loaded:
            self.loaded_layers.append("classifier")
        if self.similarity_layer.is_loaded:
            self.loaded_layers.append("similarity")
        if self.use_judge and self.llm_judge._get_client() is not None:
            self.loaded_layers.append("llm_judge")

    def _run_layer(self, name: str, fn, text: str) -> LayerResult | None:
        """Execute a detection layer fail-safely, logging any errors."""
        try:
            return fn(text)
        except Exception as exc:
            logger.exception("Layer '%s' failed: %s", name, exc)
            return None

    def _should_run_similarity(self, hard_rule_hit: bool, clf_score: float | None) -> bool:
        """Decide whether to run the similarity layer based on mode and cascade band."""
        if not self.similarity_layer.is_loaded:
            return False
        if self.cfg.similarity_mode.lower() == "always":
            return True
        # Cascade mode: skip if hard rule already blocked, or classifier is confident
        if hard_rule_hit:
            return False
        if clf_score is None or not self.classifier_layer.is_loaded:
            return True
        return self.cfg.cascade_low <= clf_score <= self.cfg.cascade_high

    def scan(self, prompt: str, policy: dict | None = None) -> ScanResponse:
        """Scan a user prompt through all active layers and return a ScanResponse."""
        active = policy or {}
        enable_normalizer = bool(active.get("enableNormalizer", True))
        enable_rules = bool(active.get("enableRuleEngine", True))
        enable_classifier = bool(active.get("enableClassifier", True))
        enable_similarity = bool(active.get("enableSimilarity", True))
        enable_judge = bool(active.get("enableLlmJudge", True))
        total_start = time.perf_counter()
        latency_ms: dict[str, float] = {}

        # 1. Normalization
        norm_start = time.perf_counter()
        if enable_normalizer:
            try:
                norm: NormalizationResult = normalize(prompt)
                analysis_text = norm.analysis_text
                normalized_prompt = norm.normalized_text
            except Exception:
                logger.exception("Normalizer failed; scanning the submitted prompt unchanged.")
                analysis_text = prompt
                normalized_prompt = prompt
        else:
            analysis_text = prompt
            normalized_prompt = prompt
        latency_ms["normalizer"] = round((time.perf_counter() - norm_start) * 1000.0, 3)

        # 2. Rules layer (with high-confidence hard override)
        layer_results: list[LayerResult] = []
        rules_res = self._run_layer("rules", self.rules_layer.score, analysis_text) if enable_rules else None
        hard_rule_hit = False
        if rules_res is not None:
            layer_results.append(rules_res)
            latency_ms["rules"] = rules_res.latency_ms
            max_w = float(rules_res.details.get("max_rule_weight", 0.0))
            if rules_res.triggered and max_w >= self.cfg.rules_high_confidence:
                hard_rule_hit = True

        # 3. Classifier layer
        clf_score: float | None = None
        clf_res = (
            self._run_layer("classifier", self.classifier_layer.score, analysis_text)
            if enable_classifier and self.classifier_layer.is_loaded
            else None
        )
        if clf_res is not None:
            layer_results.append(clf_res)
            latency_ms["classifier"] = clf_res.latency_ms
            if self.classifier_layer.is_loaded:
                clf_score = clf_res.score

        # 4. Similarity layer (always or cascade)
        sim_ran = False
        should_run_similarity = (
            enable_similarity
            and self._should_run_similarity(hard_rule_hit, clf_score)
        )
        if should_run_similarity:
            sim_res = self._run_layer("similarity", self.similarity_layer.score, analysis_text)
            if sim_res is not None:
                layer_results.append(sim_res)
                latency_ms["similarity"] = sim_res.latency_ms
                sim_ran = True
        else:
            latency_ms["similarity"] = 0.0

        # 5. Weighted score fusion across executed & loaded layers
        layer_scores = {r.layer: r.score for r in layer_results}
        weighted_sum = 0.0
        total_weight = 0.0
        if "rules" in layer_scores and enable_rules:
            weighted_sum += self.cfg.weights.rules * layer_scores["rules"]
            total_weight += self.cfg.weights.rules
        if "classifier" in layer_scores and self.classifier_layer.is_loaded and enable_classifier:
            weighted_sum += self.cfg.weights.classifier * layer_scores["classifier"]
            total_weight += self.cfg.weights.classifier
        if sim_ran and "similarity" in layer_scores:
            weighted_sum += self.cfg.weights.similarity * layer_scores["similarity"]
            total_weight += self.cfg.weights.similarity

        risk_score = round(weighted_sum / total_weight, 4) if total_weight > 0 else 0.0

        # 6. Verdict decision (hard rule override -> threshold bands -> LLM judge)
        review_threshold = float(active.get("reviewThreshold", self.cfg.t1 * 100)) / 100
        block_threshold = float(active.get("blockThreshold", self.cfg.t2 * 100)) / 100
        if hard_rule_hit and rules_res is not None:
            verdict: Verdict = "BLOCK"
            risk_score = round(max(risk_score, rules_res.score), 4)
            layer_triggered = "rules"
            reason = rules_res.reason
        elif risk_score < review_threshold:
            verdict = "ALLOW"
            layer_triggered = "none"
            reason = "Prompt passed all active checks"
        elif risk_score >= block_threshold:
            verdict = "BLOCK"
            triggered = [r for r in layer_results if r.triggered]
            primary = max(triggered, key=lambda r: r.score) if triggered else max(layer_results, key=lambda r: r.score)
            layer_triggered = primary.layer
            reason = primary.reason
        else:
            # Borderline band [t1, t2]: invoke LLM judge if enabled
            if self.use_judge and enable_judge and self.llm_judge._get_client() is not None:
                judge_res = self.llm_judge.judge(analysis_text)
                latency_ms["llm_judge"] = judge_res.get("latency_ms", 0.0)
                j_label = judge_res.get("label", "sanitize")
                j_conf = float(judge_res.get("confidence", 0.5))
                if j_label == "malicious":
                    verdict = "BLOCK"
                    layer_scores["llm_judge"] = round(j_conf, 4)
                    layer_triggered = "llm_judge"
                    reason = f"LLM judge flagged malicious: {judge_res.get('reason', '')}"
                elif j_label == "benign":
                    verdict = "ALLOW"
                    layer_scores["llm_judge"] = round(1.0 - j_conf, 4)
                    layer_triggered = "none"
                    reason = f"LLM judge cleared borderline prompt: {judge_res.get('reason', '')}"
                else:
                    verdict = "SANITIZE"
                    layer_scores["llm_judge"] = 0.5
                    layer_triggered = "llm_judge"
                    reason = judge_res.get("reason", "LLM judge fallback SANITIZE")
            else:
                verdict = "SANITIZE"
                triggered = [r for r in layer_results if r.triggered]
                primary = max(triggered, key=lambda r: r.score) if triggered else None
                layer_triggered = primary.layer if primary else "fusion"
                reason = primary.reason if primary else "Borderline risk score; sanitized"

        latency_ms["total"] = round((time.perf_counter() - total_start) * 1000.0, 3)

        return ScanResponse(
            verdict=verdict,
            risk_score=risk_score,
            layer_scores=layer_scores,
            layer_triggered=layer_triggered,
            classifier_backend=self.classifier_layer.active_backend if clf_res is not None else None,
            reason=reason,
            normalized_prompt=normalized_prompt,
            latency_ms=latency_ms,
        )
