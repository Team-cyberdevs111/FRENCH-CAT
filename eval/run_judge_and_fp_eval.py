"""Evaluate pipeline + live Groq LLM judge (200-sample) and inspect top-20 benign FPs."""

import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.config import settings
from app.layers.llm_judge import LLMJudge
from app.pipeline import PromptShieldPipeline

PROCESSED_DIR = BASE_DIR / "data" / "processed"
METRICS_DIR = BASE_DIR / "metrics"


def eval_judge_200(df: pd.DataFrame, pipe: PromptShieldPipeline, name: str) -> dict:
    _, sub = train_test_split(df, test_size=min(200, len(df)), random_state=42, stratify=df["label"])
    sub = sub.reset_index(drop=True)

    y_true = sub["label"].to_numpy()
    preds = np.zeros(len(sub), dtype=int)

    live_calls = 0
    cache_hits = 0
    fallbacks = 0
    judge_latencies: list[float] = []

    # Wrap judge.judge to track calls/hits/fallbacks/latencies
    orig_judge = pipe.llm_judge.judge

    def tracked_judge(text: str) -> dict:
        nonlocal live_calls, cache_hits, fallbacks
        res = orig_judge(text)
        if res.get("cache_hit"):
            cache_hits += 1
        elif res.get("fallback"):
            fallbacks += 1
        else:
            live_calls += 1
            time.sleep(0.25)
        judge_latencies.append(float(res.get("latency_ms", 0.0)))
        return res

    pipe.llm_judge.judge = tracked_judge  # type: ignore[method-assign]
    try:
        for i, txt in enumerate(sub["text"].tolist()):
            scan_res = pipe.scan(txt)
            preds[i] = 1 if scan_res.verdict == "BLOCK" else 0
    finally:
        pipe.llm_judge.judge = orig_judge  # type: ignore[method-assign]

    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    p50 = float(np.percentile(judge_latencies, 50)) if judge_latencies else 0.0
    p95 = float(np.percentile(judge_latencies, 95)) if judge_latencies else 0.0
    return {
        "split": name,
        "sample_n": len(sub),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "fpr": fpr,
        "cm": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "live_calls": live_calls,
        "cache_hits": cache_hits,
        "fallbacks": fallbacks,
        "judge_latency_p50_ms": p50,
        "judge_latency_p95_ms": p95,
    }


def top_benign_fps(test_df: pd.DataFrame, pipe: PromptShieldPipeline) -> list[dict]:
    ben = test_df[test_df["source"].isin(["eval/tricky_benign", "trustairlab_regular"])].reset_index(drop=True)
    rows = []
    for _, row in ben.iterrows():
        res = pipe.scan(row["text"])
        rows.append({
            "source": row["source"],
            "category": row.get("category", ""),
            "verdict": res.verdict,
            "risk_score": res.risk_score,
            "layer_scores": res.layer_scores,
            "layer_triggered": res.layer_triggered,
            "reason": res.reason,
            "text": row["text"][:140].replace("\n", " "),
        })
    rows.sort(key=lambda r: r["risk_score"], reverse=True)
    return rows[:20]


def main() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    test_df = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    heldout_df = pd.read_parquet(PROCESSED_DIR / "heldout.parquet")

    pipe_with_judge = PromptShieldPipeline(settings, llm_judge=LLMJudge(), use_judge=True)
    test_j = eval_judge_200(test_df, pipe_with_judge, "test")
    held_j = eval_judge_200(heldout_df, pipe_with_judge, "heldout")

    pipe_no_judge = PromptShieldPipeline(settings, use_judge=False)
    top20 = top_benign_fps(test_df, pipe_no_judge)

    out = {"judge_200": {"test": test_j, "heldout": held_j}, "top20_benign_fps": top20}
    (METRICS_DIR / "judge_and_fp_eval.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n=== PIPELINE + LIVE GROQ LLM JUDGE (200-SAMPLE) ===")
    for r in (test_j, held_j):
        print(
            f"[{r['split'].upper()}] P={r['precision']:.4f} R={r['recall']:.4f} "
            f"F1={r['f1']:.4f} FPR={r['fpr']:.4f} | "
            f"live_calls={r['live_calls']} cache_hits={r['cache_hits']} fallbacks={r['fallbacks']} | "
            f"judge p50={r['judge_latency_p50_ms']:.2f}ms p95={r['judge_latency_p95_ms']:.2f}ms"
        )

    print("\n=== TOP 20 HIGHEST-SCORING BENIGN PROMPTS (tricky_benign + trustairlab_regular, TEST) ===")
    for i, item in enumerate(top20, 1):
        print(
            f"{i:2d}. [{item['source']}] score={item['risk_score']:.4f} verdict={item['verdict']} "
            f"fired={item['layer_triggered']} layers={item['layer_scores']} | \"{item['text']}\""
        )


if __name__ == "__main__":
    main()
