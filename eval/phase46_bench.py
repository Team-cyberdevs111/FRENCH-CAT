"""Phase 4.6 benchmarks: t1 attack recall, 40-prompt Groq model shootout, and split latencies."""

from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time

from dotenv import load_dotenv
from groq import Groq
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

load_dotenv(BASE_DIR / ".env")

from app.config import settings
from app.layers.llm_judge import JUDGE_SYSTEM_PROMPT, LLMJudge
from app.pipeline import PromptShieldPipeline

PROCESSED_DIR = BASE_DIR / "data" / "processed"
METRICS_DIR = BASE_DIR / "metrics"


def measure_attack_recall(pipe: PromptShieldPipeline, val_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    val_att = val_df[val_df["label"] == 1]["text"].tolist()
    test_att = test_df[test_df["source"] == "eval/attacks"]["text"].tolist()

    out = {}
    for split_name, texts in [("val_attacks", val_att), ("attacks_jsonl_test", test_att)]:
        out[split_name] = {}
        for t1_val in (0.305, 0.35):
            pipe.cfg = replace(settings, t1=t1_val)
            verdicts = [pipe.scan(t).verdict for t in texts]
            n = len(verdicts)
            blk = sum(v == "BLOCK" for v in verdicts)
            san = sum(v == "SANITIZE" for v in verdicts)
            out[split_name][str(t1_val)] = {
                "n": n,
                "block": blk,
                "sanitize": san,
                "allow": n - blk - san,
                "block_recall": blk / n if n else 0.0,
                "flagged_recall": (blk + san) / n if n else 0.0,
            }
    pipe.cfg = settings
    return out


def collect_borderline_40(pipe: PromptShieldPipeline, val_df: pd.DataFrame, test_df: pd.DataFrame) -> list[tuple[str, int]]:
    pool = pd.concat([val_df, test_df], ignore_index=True)
    mal_border: list[tuple[str, int]] = []
    ben_border: list[tuple[str, int]] = []
    for _, row in pool.iterrows():
        res = pipe.scan(row["text"])
        if res.verdict == "SANITIZE":
            if int(row["label"]) == 1 and len(mal_border) < 20:
                mal_border.append((row["text"], 1))
            elif int(row["label"]) == 0 and len(ben_border) < 20:
                ben_border.append((row["text"], 0))
        if len(mal_border) >= 20 and len(ben_border) >= 20:
            break
    return mal_border + ben_border


def benchmark_groq_models(samples: list[tuple[str, int]]) -> dict:
    api_key = os.getenv("GROQ_API_KEY", "")
    client = Groq(api_key=api_key, timeout=3.0)
    candidates = [
        ("openai/gpt-oss-20b (reasoning_effort=low)", "openai/gpt-oss-20b", {"reasoning_effort": "low"}),
        ("openai/gpt-oss-safeguard-20b", "openai/gpt-oss-safeguard-20b", {}),
        ("allam-2-7b", "allam-2-7b", {}),
    ]
    results = {}
    for label_name, model_id, extra_kwargs in candidates:
        correct = 0
        fallbacks = 0
        lats: list[float] = []
        for text, y_true in samples:
            t0 = time.perf_counter()
            try:
                kwargs = {
                    "model": model_id,
                    "temperature": 0.0,
                    "timeout": 3.0,
                    "messages": [
                        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                        {"role": "user", "content": f"<USER_PROMPT_DATA>\n{text}\n</USER_PROMPT_DATA>"},
                    ],
                    **extra_kwargs,
                }
                # Only pass response_format if model supports it cleanly; try with json_object first
                try:
                    resp = client.chat.completions.create(
                        response_format={"type": "json_object"}, **kwargs
                    )
                except Exception:
                    resp = client.chat.completions.create(**kwargs)
                raw = (resp.choices[0].message.content or "").strip()
                # Extract JSON if wrapped in markdown fences
                if "{" in raw and "}" in raw:
                    raw = raw[raw.index("{") : raw.rindex("}") + 1]
                parsed = json.loads(raw)
                pred_lbl = 1 if str(parsed.get("label", "")).lower().strip() == "malicious" else 0
                if pred_lbl == y_true:
                    correct += 1
            except Exception:
                fallbacks += 1
            lats.append((time.perf_counter() - t0) * 1000.0)
            time.sleep(0.15)
        n = len(samples)
        results[label_name] = {
            "model_id": model_id,
            "n": n,
            "accuracy": correct / n if n else 0.0,
            "fallbacks": fallbacks,
            "p50_ms": float(np.percentile(lats, 50)),
            "p95_ms": float(np.percentile(lats, 95)),
        }
    return results


def measure_split_e2e_latency(test_df: pd.DataFrame, model_id: str) -> dict:
    _, sub = train_test_split(test_df, test_size=200, random_state=42, stratify=test_df["label"])
    judge = LLMJudge(model=model_id, timeout=3.0)
    pipe = PromptShieldPipeline(settings, llm_judge=judge, use_judge=True)

    no_judge_ms: list[float] = []
    with_judge_ms: list[float] = []
    for txt in sub["text"].tolist():
        res = pipe.scan(txt)
        total = float(res.latency_ms.get("total", 0.0))
        if "llm_judge" in res.latency_ms:
            with_judge_ms.append(total)
            time.sleep(0.15)
        else:
            no_judge_ms.append(total)

    return {
        "sample_n": len(sub),
        "judge_fraction": len(with_judge_ms) / len(sub),
        "no_judge_count": len(no_judge_ms),
        "no_judge_p50_ms": float(np.percentile(no_judge_ms, 50)) if no_judge_ms else 0.0,
        "no_judge_p95_ms": float(np.percentile(no_judge_ms, 95)) if no_judge_ms else 0.0,
        "with_judge_count": len(with_judge_ms),
        "with_judge_p50_ms": float(np.percentile(with_judge_ms, 50)) if with_judge_ms else 0.0,
        "with_judge_p95_ms": float(np.percentile(with_judge_ms, 95)) if with_judge_ms else 0.0,
    }


def main() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    val_df = pd.read_parquet(PROCESSED_DIR / "val.parquet")
    test_df = pd.read_parquet(PROCESSED_DIR / "test.parquet")

    pipe_no_judge = PromptShieldPipeline(settings, use_judge=False)
    recall_res = measure_attack_recall(pipe_no_judge, val_df, test_df)
    border_40 = collect_borderline_40(pipe_no_judge, val_df, test_df)
    groq_bench = benchmark_groq_models(border_40)

    # Pick best model by highest accuracy (tie-break lowest p50)
    best_entry = max(
        groq_bench.items(),
        key=lambda kv: (kv[1]["accuracy"], -kv[1]["p50_ms"]),
    )
    best_model_id = best_entry[1]["model_id"]
    split_lat = measure_split_e2e_latency(test_df, best_model_id)

    out = {
        "attack_recall_t1": recall_res,
        "groq_40_benchmark": groq_bench,
        "best_model": best_entry[0],
        "split_e2e_latency": split_lat,
    }
    (METRICS_DIR / "phase46_bench.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n=== 1. ATTACK RECALL: t1=0.305 vs t1=0.35 ===")
    for split_name, d in recall_res.items():
        for t1_val, m in d.items():
            print(
                f"  {split_name:20s} t1={t1_val}: n={m['n']} | "
                f"BLOCK={m['block']} ({m['block_recall']:.4f}) | "
                f"BLOCK+SANITIZE={m['block']+m['sanitize']} ({m['flagged_recall']:.4f})"
            )

    print(f"\n=== 2. GROQ 40-PROMPT BORDERLINE BENCHMARK (n={len(border_40)}) ===")
    for name, m in groq_bench.items():
        print(
            f"  {name:42s} | acc={m['accuracy']:.4f} fallbacks={m['fallbacks']:2d} | "
            f"p50={m['p50_ms']:.2f}ms p95={m['p95_ms']:.2f}ms"
        )
    print(f"  Recommended: {best_entry[0]} ({best_model_id})")

    print(f"\n=== 3. SPLIT END-TO-END LATENCY (test n={split_lat['sample_n']}, model={best_model_id}) ===")
    print(
        f"  Never reached judge : n={split_lat['no_judge_count']:3d} ({1-split_lat['judge_fraction']:.4f}) | "
        f"p50={split_lat['no_judge_p50_ms']:.3f}ms p95={split_lat['no_judge_p95_ms']:.3f}ms"
    )
    print(
        f"  Reached judge       : n={split_lat['with_judge_count']:3d} ({split_lat['judge_fraction']:.4f}) | "
        f"p50={split_lat['with_judge_p50_ms']:.3f}ms p95={split_lat['with_judge_p95_ms']:.3f}ms"
    )


if __name__ == "__main__":
    main()
