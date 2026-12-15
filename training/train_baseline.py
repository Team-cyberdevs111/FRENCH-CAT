"""Train TF-IDF + Logistic Regression baseline classifier for PromptShield."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import FeatureUnion, Pipeline

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
METRICS_DIR = BASE_DIR / "metrics"


def build_pipeline() -> Pipeline:
    """Build TF-IDF (word 1-2 + char 3-5) + balanced LogisticRegression pipeline."""
    features = FeatureUnion(
        [
            (
                "word_tfidf",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    max_features=50000,
                    sublinear_tf=True,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=50000,
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    return Pipeline(
        [
            ("features", features),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    C=1.0,
                    random_state=42,
                ),
            ),
        ]
    )


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    """Compute precision, recall, F1, FPR, ROC-AUC, and confusion matrix."""
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "fpr": fpr,
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def tune_threshold_for_fpr(
    y_val: np.ndarray, val_probs: np.ndarray, max_fpr: float = 0.02
) -> float:
    """Find the lowest threshold on val that keeps FPR strictly below max_fpr."""
    candidates = np.linspace(0.05, 0.99, 189)
    best_thresh = 0.99
    for t in candidates:
        preds = (val_probs >= t).astype(int)
        tn, fp, _, _ = confusion_matrix(y_val, preds, labels=[0, 1]).ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        if fpr < max_fpr:
            best_thresh = float(t)
            break
    return best_thresh


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    val_df = pd.read_parquet(PROCESSED_DIR / "val.parquet")
    test_df = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    heldout_df = pd.read_parquet(PROCESSED_DIR / "heldout.parquet")

    pipe = build_pipeline()
    pipe.fit(train_df["text"].tolist(), train_df["label"].to_numpy())

    val_probs = pipe.predict_proba(val_df["text"].tolist())[:, 1]
    threshold = tune_threshold_for_fpr(val_df["label"].to_numpy(), val_probs, max_fpr=0.02)

    val_metrics = compute_metrics(val_df["label"].to_numpy(), val_probs, threshold)
    test_probs = pipe.predict_proba(test_df["text"].tolist())[:, 1]
    test_metrics = compute_metrics(test_df["label"].to_numpy(), test_probs, threshold)
    heldout_probs = pipe.predict_proba(heldout_df["text"].tolist())[:, 1]
    heldout_metrics = compute_metrics(heldout_df["label"].to_numpy(), heldout_probs, threshold)

    artifact = {
        "pipeline": pipe,
        "threshold": threshold,
        "backend": "tfidf",
    }
    model_path = MODELS_DIR / "baseline.joblib"
    joblib.dump(artifact, model_path)

    all_metrics = {
        "model": "tfidf_logreg",
        "tuned_threshold": threshold,
        "val": val_metrics,
        "test": test_metrics,
        "heldout": heldout_metrics,
    }
    metrics_path = METRICS_DIR / "baseline_metrics.json"
    metrics_path.write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")

    print(f"\nSaved model to {model_path}")
    print(f"Saved metrics to {metrics_path}")
    print(f"Tuned threshold (val FPR < 2%): {threshold:.4f}")
    for split_name, m in [("val", val_metrics), ("test", test_metrics), ("heldout", heldout_metrics)]:
        cm = m["confusion_matrix"]
        print(
            f"\n[{split_name.upper()}] "
            f"Precision={m['precision']:.4f} | Recall={m['recall']:.4f} | "
            f"F1={m['f1']:.4f} | FPR={m['fpr']:.4f} | ROC-AUC={m['roc_auc']:.4f} | "
            f"CM=(TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}, TP={cm['tp']})"
        )


if __name__ == "__main__":
    main()
