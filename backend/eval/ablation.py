"""Ablation study, cascade-vs-always-on tradeoff, per-category/source eval, and LLM judge row."""

import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.config import settings
from app.layers.classifier import ClassifierLayer
from app.layers.llm_judge import LLMJudge
from app.layers.normalizer import normalize
from app.layers.rules import RulesLayer
from app.layers.similarity import SimilarityLayer
from training.build_index import build_indices

PROCESSED_DIR = BASE_DIR / "data" / "processed"
METRICS_DIR = BASE_DIR / "metrics"

EMBEDDING_MODELS = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
]


def _metrics_at(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    preds = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "fpr": fpr,
        "roc_auc": (
            float(roc_auc_score(y_true, scores))
            if len(np.unique(y_true)) > 1 else 0.0
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _metrics_with_hard_override(y_true: np.ndarray, scores: np.ndarray, hard_rule_hit: np.ndarray, threshold: float) -> dict:
    """
    Calculate metrics while enforcing hard-rule decisions.

    A hard-rule hit is always classified as malicious,
    regardless of the model's score or threshold.
    """

    preds = (scores >= threshold).astype(int)

    # Enforce the same hard-block behavior as the live pipeline.
    preds = np.logical_or(preds, hard_rule_hit).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, preds, labels=[0, 1]
    ).ravel()

    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    return {
        "threshold": float(threshold),
        "precision": float(
            precision_score(y_true, preds, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, preds, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, preds, zero_division=0)
        ),
        "fpr": fpr,
        "roc_auc": (
            float(roc_auc_score(y_true, scores))
            if len(np.unique(y_true)) > 1 else 0.0
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _metrics_from_preds(y_true: np.ndarray, preds: np.ndarray, scores: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "fpr": fpr,
        "roc_auc": float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) > 1 else 0.0,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _tune_threshold_on_val(y_val: np.ndarray, scores: np.ndarray, max_fpr: float = 0.02) -> float:
    best_t = 0.99
    for t in np.linspace(0.05, 0.99, 189):
        m = _metrics_at(y_val, scores, float(t))
        if m["fpr"] < max_fpr:
            best_t = float(t)
            break
    return best_t


def _fit_fusion_on_val(
    y_val: np.ndarray,
    s_rules: np.ndarray,
    r_hard: np.ndarray,
    s_clf: np.ndarray,
    s_sim: np.ndarray,
    max_fpr: float = 0.02,
) -> tuple[tuple[float, float, float], float, float]:
    """Grid-search 3-way weights + t2 on val only for FPR < 2% (with hard rule override)."""
    best_weights = (0.20, 0.45, 0.35)
    best_t2 = 0.70
    best_f1 = -1.0

    # Non-hard rules feed weighted fusion
    r_soft = np.where(r_hard, 0.0, s_rules)

    grid = np.linspace(0.0, 1.0, 11)
    for wr in grid:
        for wc in grid:
            ws = round(1.0 - wr - wc, 6)
            if ws < -1e-9:
                continue
            ws = max(0.0, ws)
            fused = wr * r_soft + wc * s_clf + ws * s_sim
            for t in np.linspace(0.15, 0.95, 81):
                preds = np.where(r_hard | (fused >= t), 1, 0)
                tn, fp, _, _ = confusion_matrix(y_val, preds, labels=[0, 1]).ravel()
                fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
                if fpr < max_fpr:
                    f1 = f1_score(y_val, preds, zero_division=0)
                    if f1 > best_f1:
                        best_f1 = f1
                        best_weights = (float(round(wr, 2)), float(round(wc, 2)), float(round(ws, 2)))
                        best_t2 = float(round(t, 4))

    best_t1 = float(round(max(0.15, best_t2 * 0.5), 4))
    return best_weights, best_t1, best_t2


def _compute_fusion_scores(
    s_rules: np.ndarray,
    r_hard: np.ndarray,
    s_clf: np.ndarray,
    s_sim: np.ndarray,
    weights: tuple[float, float, float],
    cascade: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute fused scores and binary block-threshold inputs for always-on or cascade."""
    wr, wc, ws = weights
    r_soft = np.where(r_hard, 0.0, s_rules)
    if not cascade:
        fused = wr * r_soft + wc * s_clf + ws * s_sim
    else:
        in_band = (~r_hard) & (s_clf >= settings.cascade_low) & (s_clf <= settings.cascade_high)
        denom_rc = wr + wc if (wr + wc) > 0 else 1.0
        fused_rc = (wr * r_soft + wc * s_clf) / denom_rc
        fused_all = wr * r_soft + wc * s_clf + ws * s_sim
        fused = np.where(in_band, fused_all, fused_rc)
    effective = np.where(r_hard, np.maximum(fused, s_rules), fused)
    return effective, r_hard


def _measure_end_to_end_latencies(
    texts: list[str],
    rules_layer: RulesLayer,
    clf_layer: ClassifierLayer,
    sim_layer: SimilarityLayer,
    sample_n: int = 100,
) -> dict[str, dict[str, float]]:
    sample = texts[:sample_n]
    _ = sim_layer.score(sample[0])
    sim_layer._cache.clear()

    always_ms: list[float] = []
    cascade_ms: list[float] = []
    layer_lats: dict[str, list[float]] = {"normalizer": [], "rules": [], "classifier": [], "similarity": []}

    for t in sample:
        t0 = time.perf_counter()
        norm_text = normalize(t).analysis_text
        t_norm = (time.perf_counter() - t0) * 1000.0
        r_res = rules_layer.score(norm_text)
        hard = r_res.triggered and float(r_res.details.get("max_rule_weight", 0.0)) >= settings.rules_high_confidence
        c_res = clf_layer.score(norm_text)
        s_res = sim_layer.score(norm_text)

        layer_lats["normalizer"].append(t_norm)
        layer_lats["rules"].append(r_res.latency_ms)
        layer_lats["classifier"].append(c_res.latency_ms)
        layer_lats["similarity"].append(s_res.latency_ms)

        always_ms.append(t_norm + r_res.latency_ms + c_res.latency_ms + s_res.latency_ms)
        if hard:
            cascade_ms.append(t_norm + r_res.latency_ms)
        elif settings.cascade_low <= c_res.score <= settings.cascade_high:
            cascade_ms.append(t_norm + r_res.latency_ms + c_res.latency_ms + s_res.latency_ms)
        else:
            cascade_ms.append(t_norm + r_res.latency_ms + c_res.latency_ms)

    return {
        "always_on": {"p50_ms": float(np.percentile(always_ms, 50)), "p95_ms": float(np.percentile(always_ms, 95))},
        "cascade": {"p50_ms": float(np.percentile(cascade_ms, 50)), "p95_ms": float(np.percentile(cascade_ms, 95))},
        "per_layer": {
            k: {"p50_ms": float(np.percentile(v, 50)), "p95_ms": float(np.percentile(v, 95))}
            for k, v in layer_lats.items()
        },
    }


def _score_split(
    df: pd.DataFrame,
    rules_layer: RulesLayer,
    clf_layer: ClassifierLayer,
    sim_layer: SimilarityLayer,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    norm_texts = [normalize(t).analysis_text for t in df["text"].tolist()]
    r_results = [rules_layer.score(t) for t in norm_texts]
    s_rules = np.array([r.score for r in r_results], dtype=np.float32)
    r_hard = np.array(
        [r.triggered and float(r.details.get("max_rule_weight", 0.0)) >= settings.rules_high_confidence for r in r_results],
        dtype=bool,
    )
    s_clf = np.array([clf_layer.score(t).score for t in norm_texts], dtype=np.float32)
    s_sim = np.array([r.score for r in sim_layer.score_batch(norm_texts)], dtype=np.float32)
    y = df["label"].to_numpy()
    return y, s_rules, r_hard, s_clf, s_sim


def _run_judge_sample(
    df: pd.DataFrame,
    scores: np.ndarray,
    r_hard: np.ndarray,
    t1: float,
    t2: float,
    judge: LLMJudge,
    sample_n: int = 200,
) -> tuple[dict, int]:
    """Evaluate pipeline + LLM judge on a stratified 200-prompt sample."""
    idx_all = np.arange(len(df))
    _, sub_idx = train_test_split(
        idx_all, test_size=min(sample_n, len(df)), random_state=42, stratify=df["label"].to_numpy()
    )
    y_sub = df["label"].to_numpy()[sub_idx]
    sc_sub = scores[sub_idx]
    hard_sub = r_hard[sub_idx]
    texts_sub = [normalize(df["text"].iloc[i]).analysis_text for i in sub_idx]

    preds = np.zeros(len(sub_idx), dtype=int)
    live_calls = 0
    for j, (sc, hard, txt) in enumerate(zip(sc_sub, hard_sub, texts_sub)):
        if hard or sc > t2:
            preds[j] = 1
        elif sc < t1:
            preds[j] = 0
        else:
            res = judge.judge(txt)
            if not res.get("fallback", True) and not res.get("cache_hit", False):
                live_calls += 1
                time.sleep(0.25)
            preds[j] = 1 if res["label"] == "malicious" else 0
    return _metrics_from_preds(y_sub, preds, sc_sub), live_calls


def evaluate_model(
    model_name: str,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    heldout_df: pd.DataFrame,
    rules_layer: RulesLayer,
    clf_layer: ClassifierLayer,
    judge: LLMJudge,
) -> dict:
    slug = model_name.split("/")[-1]
    idx_dir = BASE_DIR / "models" / f"idx_{slug}"
    if settings.attack_meta_path.exists():
        default_meta = json.loads(settings.attack_meta_path.read_text(encoding="utf-8"))
        if default_meta.get("model") == model_name:
            idx_dir = settings.models_dir
    if not (idx_dir / "attack.index").exists():
        build_indices(model_name=model_name, out_dir=idx_dir)

    sim_layer = SimilarityLayer(
        model_name=model_name,
        attack_index_path=idx_dir / "attack.index",
        attack_meta_path=idx_dir / "attack_meta.json",
        benign_index_path=idx_dir / "benign.index",
    )

    y_val, r_val, rh_val, c_val, s_val = _score_split(val_df, rules_layer, clf_layer, sim_layer)
    y_test, r_test, rh_test, c_test, s_test = _score_split(test_df, rules_layer, clf_layer, sim_layer)
    y_held, r_held, rh_held, c_held, s_held = _score_split(heldout_df, rules_layer, clf_layer, sim_layer)

    # Use exact same threshold as train_baseline.py for classifier_only
    t_clf = clf_layer._threshold
    t_rules = _tune_threshold_on_val(y_val, r_val)
    t_sim = _tune_threshold_on_val(y_val, s_val)

    wr_rc = settings.weights.rules / (settings.weights.rules + settings.weights.classifier)
    wc_rc = 1.0 - wr_rc
    rc_val = wr_rc * r_val + wc_rc * c_val
    rc_test = wr_rc * r_test + wc_rc * c_test
    rc_held = wr_rc * r_held + wc_rc * c_held
    t_rc = _tune_threshold_on_val(y_val, rc_val)

    weights, t1, t2 = _fit_fusion_on_val(y_val, r_val, rh_val, c_val, s_val, max_fpr=0.02)

    always_test, _ = _compute_fusion_scores(r_test, rh_test, c_test, s_test, weights, cascade=False)
    always_held, _ = _compute_fusion_scores(r_held, rh_held, c_held, s_held, weights, cascade=False)
    casc_test, _ = _compute_fusion_scores(r_test, rh_test, c_test, s_test, weights, cascade=True)
    casc_held, _ = _compute_fusion_scores(r_held, rh_held, c_held, s_held, weights, cascade=True)

    configs = {
        "rules_only": (r_test, r_held, t_rules),
        "classifier_only": (c_test, c_held, t_clf),
        "similarity_only": (s_test, s_held, t_sim),
        "rules+classifier": (rc_test, rc_held, t_rc),
        "full_always_on": (always_test, always_held, t2),
        "full_cascade": (casc_test, casc_held, t2),
    }

    # Per-category recall on attacks.jsonl (test portion) and FPR on tricky_benign (test portion)
    test_preds_always = (
        (always_test >= t2) | rh_test
    ).astype(int)
    per_category_attacks = {}
    att_mask = test_df["source"] == "eval/attacks"
    if att_mask.any():
        for cat, grp in test_df[att_mask].groupby("category"):
            idx = grp.index.to_numpy()
            per_category_attacks[str(cat)] = {
                "count": int(len(idx)),
                "recall": float(test_preds_always[idx].mean()),
            }

    tricky_benign_fpr = None
    tb_mask = test_df["source"] == "eval/tricky_benign"
    if tb_mask.any():
        tb_idx = tb_mask.to_numpy()
        tricky_benign_fpr = float(test_preds_always[tb_idx].mean())

    per_source_test = {}
    for src, grp in test_df.groupby("source"):
        idx = grp.index.to_numpy()
        y_s = y_test[idx]
        p_s = test_preds_always[idx]
        per_source_test[str(src)] = {
            "count": int(len(idx)),
            "malicious": int((y_s == 1).sum()),
            "benign": int((y_s == 0).sum()),
            "accuracy": float((y_s == p_s).mean()),
            "fpr": float(p_s[y_s == 0].mean()) if (y_s == 0).any() else None,
            "recall": float(p_s[y_s == 1].mean()) if (y_s == 1).any() else None,
        }

    # 200-prompt stratified sample with LLM judge
    judge_test_m, calls_test = _run_judge_sample(test_df, always_test, rh_test, t1, t2, judge, 200)
    judge_held_m, calls_held = _run_judge_sample(heldout_df, always_held, rh_held, t1, t2, judge, 200)

    results = {
        "embedding_model": model_name,
        "fitted_weights": {"rules": weights[0], "classifier": weights[1], "similarity": weights[2]},
        "fitted_t1": t1,
        "fitted_t2": t2,
        "latency": _measure_end_to_end_latencies(
            test_df["text"].tolist(), rules_layer, clf_layer, sim_layer, sample_n=100
        ),
        "test": {},
        "heldout": {},
        "pipeline_plus_judge_200": {
            "test": judge_test_m,
            "heldout": judge_held_m,
            "live_groq_calls": calls_test + calls_held,
        },
        "tricky_benign_test_fpr": tricky_benign_fpr,
        "per_category_attacks_test": per_category_attacks,
        "per_source_test": per_source_test,
    }
    for name, (sc_test, sc_held, thresh) in configs.items():
        if name in ("full_always_on", "full_cascade"):
            results["test"][name] = _metrics_with_hard_override(
                y_test, sc_test, rh_test, thresh
            )
            results["heldout"][name] = _metrics_with_hard_override(
                y_held, sc_held, rh_held, thresh
            )
        else:
            results["test"][name] = _metrics_at(y_test, sc_test, thresh)
            results["heldout"][name] = _metrics_at(y_held, sc_held, thresh)
    return results


def main() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    val_df = pd.read_parquet(PROCESSED_DIR / "val.parquet")
    test_df = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    heldout_df = pd.read_parquet(PROCESSED_DIR / "heldout.parquet")

    rules_layer = RulesLayer()
    clf_layer = ClassifierLayer(
    backend=settings.classifier_backend,
    model_path=settings.baseline_model_path,
    transformer_model_path=settings.transformer_model_path,
    max_len=settings.transformer_max_len,
    use_int8=settings.transformer_use_int8,
    )

    print(
        f"[ABLATION] Configured backend: {clf_layer.backend} | "
        f"Active backend: {clf_layer.active_backend} | "
        f"Loaded: {clf_layer.is_loaded}"
    )

    if not clf_layer.is_loaded:
        raise RuntimeError("Classifier failed to load.")

    if clf_layer.active_backend != "transformer":
        raise RuntimeError(
            "Ablation must evaluate DeBERTa, but the active backend is not transformer."
        )
    judge = LLMJudge()

    all_results = {}
    for model_name in EMBEDDING_MODELS:
        print(f"\n=== Running ablation for {model_name} ===")
        all_results[model_name] = evaluate_model(
            model_name, val_df, test_df, heldout_df, rules_layer, clf_layer, judge
        )

    out_path = METRICS_DIR / "ablation_results.json"
    out_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")

    for model_name, res in all_results.items():
        print(f"\n>>> MODEL: {model_name}")
        print(
            f"    Fitted weights (val): {res['fitted_weights']} | "
            f"t1={res['fitted_t1']} | t2={res['fitted_t2']}"
        )
        lat = res["latency"]
        print(
            f"    End-to-End Latency (100 prompts CPU): "
            f"ALWAYS-ON p50={lat['always_on']['p50_ms']:.3f}ms p95={lat['always_on']['p95_ms']:.3f}ms | "
            f"CASCADE p50={lat['cascade']['p50_ms']:.3f}ms p95={lat['cascade']['p95_ms']:.3f}ms"
        )
        for split in ("test", "heldout"):
            print(f"    [{split.upper()}]")
            for cfg_name, m in res[split].items():
                print(
                    f"      {cfg_name:18s} | P={m['precision']:.4f} R={m['recall']:.4f} "
                    f"F1={m['f1']:.4f} FPR={m['fpr']:.4f} AUC={m['roc_auc']:.4f}"
                )
        pj = res["pipeline_plus_judge_200"]
        print(
            f"    [PIPELINE + LLM JUDGE (200-sample, live_calls={pj['live_groq_calls']})]\n"
            f"      test   : P={pj['test']['precision']:.4f} R={pj['test']['recall']:.4f} F1={pj['test']['f1']:.4f} FPR={pj['test']['fpr']:.4f}\n"
            f"      heldout: P={pj['heldout']['precision']:.4f} R={pj['heldout']['recall']:.4f} F1={pj['heldout']['f1']:.4f} FPR={pj['heldout']['fpr']:.4f}"
        )
        print(f"    Tricky-Benign (test portion) FPR: {res['tricky_benign_test_fpr']:.4f}")
        print("    Per-Category Recall on attacks.jsonl (test portion):")
        for cat, info in res["per_category_attacks_test"].items():
            print(f"      {cat:28s} (n={info['count']:2d}): recall={info['recall']:.4f}")
        print("    Per-Source Breakdown on test:")
        for src, info in res["per_source_test"].items():
            print(
                f"      {src:38s} (n={info['count']:4d}): acc={info['accuracy']:.4f} "
                f"fpr={info['fpr'] if info['fpr'] is not None else 'N/A'} "
                f"recall={info['recall'] if info['recall'] is not None else 'N/A'}"
            )


if __name__ == "__main__":
    main()
