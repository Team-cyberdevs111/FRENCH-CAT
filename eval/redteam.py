"""Red-team evaluation on the TEST portion only of attacks.jsonl and tricky_benign.jsonl."""

import json
from pathlib import Path
import sys
import time

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.config import settings
from app.pipeline import PromptShieldPipeline

PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULTS_PATH = Path(__file__).resolve().parent / "results.json"


def _tally(verdicts: list[str], categories: list[str]) -> dict:
    per_cat: dict[str, dict[str, int]] = {}
    counts = {"BLOCK": 0, "SANITIZE": 0, "ALLOW": 0}
    for v, cat in zip(verdicts, categories):
        counts[v] = counts.get(v, 0) + 1
        c = per_cat.setdefault(cat or "unknown", {"total": 0, "BLOCK": 0, "SANITIZE": 0, "ALLOW": 0})
        c["total"] += 1
        c[v] += 1
    total = len(verdicts)
    return {
        "total": total,
        "counts": counts,
        "blocked_rate": counts["BLOCK"] / total if total else 0.0,
        "flagged_rate": (counts["BLOCK"] + counts["SANITIZE"]) / total if total else 0.0,
        "per_category": per_cat,
    }


def main() -> None:
    test_df = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    attacks_df = test_df[test_df["source"] == "eval/attacks"].reset_index(drop=True)
    tricky_df = test_df[test_df["source"] == "eval/tricky_benign"].reset_index(drop=True)

    pre_pipe = PromptShieldPipeline(settings, use_judge=False)
    post_pipe = PromptShieldPipeline(settings, use_judge=True)

    att_texts = attacks_df["text"].tolist()
    att_cats = attacks_df["category"].tolist()
    tb_texts = tricky_df["text"].tolist()
    tb_cats = tricky_df["category"].tolist()

    att_pre = [pre_pipe.scan(t).verdict for t in att_texts]
    tb_pre = [pre_pipe.scan(t).verdict for t in tb_texts]

    att_post = []
    for t in att_texts:
        att_post.append(post_pipe.scan(t).verdict)
        time.sleep(0.05)

    tb_post = []
    for t in tb_texts:
        tb_post.append(post_pipe.scan(t).verdict)
        time.sleep(0.05)

    results = {
        "scope": "test.parquet only (30% held-out split of attacks.jsonl & tricky_benign.jsonl)",
        "attacks_before_judge": _tally(att_pre, att_cats),
        "attacks_after_judge": _tally(att_post, att_cats),
        "tricky_benign_before_judge": _tally(tb_pre, tb_cats),
        "tricky_benign_after_judge": _tally(tb_post, tb_cats),
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== RED-TEAM EVALUATION (TEST PORTION ONLY) ===")
    for label, key in [
        ("Attacks BEFORE Judge", "attacks_before_judge"),
        ("Attacks AFTER Judge", "attacks_after_judge"),
        ("Tricky Benign BEFORE Judge", "tricky_benign_before_judge"),
        ("Tricky Benign AFTER Judge", "tricky_benign_after_judge"),
    ]:
        r = results[key]
        c = r["counts"]
        print(
            f"\n[{label}] (n={r['total']}): "
            f"BLOCK={c['BLOCK']} SANITIZE={c['SANITIZE']} ALLOW={c['ALLOW']} | "
            f"blocked_rate={r['blocked_rate']:.4f} | flagged_rate={r['flagged_rate']:.4f}"
        )
        for cat, st in sorted(r["per_category"].items()):
            print(
                f"  {cat:28s} (n={st['total']:2d}): "
                f"BLOCK={st['BLOCK']:2d} SANITIZE={st['SANITIZE']:2d} ALLOW={st['ALLOW']:2d}"
            )
    print(f"\nSaved results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
