"""Build FAISS attack and benign indices from train.parquet only."""

import argparse
import json
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def build_indices(
    model_name: str = DEFAULT_MODEL,
    out_dir: Path = MODELS_DIR,
    benign_sample_n: int = 3000,
) -> None:
    """Encode train-only malicious & benign texts and save FAISS IndexFlatIP files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_parquet(PROCESSED_DIR / "train.parquet")

    mal_df = train_df[train_df["label"] == 1].reset_index(drop=True)
    ben_df = train_df[train_df["label"] == 0]
    if len(ben_df) > benign_sample_n:
        ben_df = ben_df.sample(n=benign_sample_n, random_state=42)
    ben_df = ben_df.reset_index(drop=True)

    print(f"Loading embedding model: {model_name}")
    model = SentenceTransformer(model_name)

    print(f"Encoding {len(mal_df)} train malicious prompts...")
    mal_embs = model.encode(
        mal_df["text"].tolist(),
        batch_size=64,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float32)

    dim = mal_embs.shape[1]
    attack_index = faiss.IndexFlatIP(dim)
    attack_index.add(mal_embs)
    faiss.write_index(attack_index, str(out_dir / "attack.index"))

    meta = {
        "model": model_name,
        "dim": int(dim),
        "count": len(mal_df),
        "items": [
            {"text": t[:240], "source": s}
            for t, s in zip(mal_df["text"].tolist(), mal_df["source"].tolist())
        ],
    }
    (out_dir / "attack_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    print(f"Encoding {len(ben_df)} train benign prompts...")
    ben_embs = model.encode(
        ben_df["text"].tolist(),
        batch_size=64,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float32)

    benign_index = faiss.IndexFlatIP(dim)
    benign_index.add(ben_embs)
    faiss.write_index(benign_index, str(out_dir / "benign.index"))

    print(
        f"Saved FAISS indices to {out_dir} "
        f"(attack={attack_index.ntotal}, benign={benign_index.ntotal}, dim={dim})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FAISS similarity indices from train.parquet")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="SentenceTransformer model name")
    parser.add_argument("--out-dir", type=Path, default=MODELS_DIR, help="Output directory")
    args = parser.parse_args()
    build_indices(model_name=args.model, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
