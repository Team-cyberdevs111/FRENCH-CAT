"""Benchmark protectai/deberta-v3-base-prompt-injection-v2 on test and heldout."""

import json
from pathlib import Path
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
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
METRICS_DIR = BASE_DIR / "metrics"
MODEL_ID = "protectai/deberta-v3-base-prompt-injection-v2"


def score_dataset(
    texts: list[str],
    tokenizer,
    model,
    batch_size: int = 32,
) -> tuple[np.ndarray, float, float]:
    probs = []
    latencies = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            t0 = time.perf_counter()
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            logits = model(**enc).logits
            p = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            elapsed = (time.perf_counter() - t0) * 1000.0
            latencies.append(elapsed / len(batch))
            probs.extend(p.tolist())
    return np.array(probs, dtype=np.float32), float(np.percentile(latencies, 50)), float(np.percentile(latencies, 95))


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "fpr": fpr,
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def main() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Loading {MODEL_ID}...")
    print(
        "NOTE: Per the ProtectAI DeBERTa-v3-base-prompt-injection-v2 model card, "
        "its training mixture includes deepset/prompt-injections. Therefore, heldout "
        "results on deepset/prompt-injections reflect in-distribution performance for "
        "ProtectAI, whereas for PromptShield deepset/prompt-injections is strictly unseen."
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)

    test_df = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    heldout_df = pd.read_parquet(PROCESSED_DIR / "heldout.parquet")

    # Run on heldout (662 rows) and a 500-row stratified sample of test for CPU tractability
    held_probs, held_p50, held_p95 = score_dataset(heldout_df["text"].tolist(), tokenizer, model)
    held_metrics = compute_metrics(heldout_df["label"].to_numpy(), held_probs)

    _, test_sample = train_test_split(
        test_df, test_size=500, random_state=42, stratify=test_df["label"]
    )
    test_sample = test_sample.reset_index(drop=True)
    test_probs, test_p50, test_p95 = score_dataset(test_sample["text"].tolist(), tokenizer, model)
    test_metrics = compute_metrics(test_sample["label"].to_numpy(), test_probs)

    out = {
        "model": MODEL_ID,
        "trained_on_deepset_note": "Model card lists deepset/prompt-injections in training data.",
        "test_sample_500": {**test_metrics, "p50_ms_per_item_batched": test_p50, "p95_ms": test_p95},
        "heldout_full": {**held_metrics, "p50_ms_per_item_batched": held_p50, "p95_ms": held_p95},
    }
    (METRICS_DIR / "protectai_benchmark.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n=== ProtectAI Benchmark ===")
    for name, m in [("test (500 stratified)", out["test_sample_500"]), ("heldout (full 662)", out["heldout_full"])]:
        print(
            f"[{name}] P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} "
            f"FPR={m['fpr']:.4f} AUC={m['roc_auc']:.4f} (batched p50={m['p50_ms_per_item_batched']:.2f}ms/item)"
        )


if __name__ == "__main__":
    main()
