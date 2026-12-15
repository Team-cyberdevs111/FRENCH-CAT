"""Download, clean, dedupe, and split datasets for PromptShield."""

import hashlib
import json
import logging
from pathlib import Path
import re
import sys

from datasets import get_dataset_config_names, load_dataset
import pandas as pd
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
EVAL_DATA_DIR = BASE_DIR / "eval" / "data"
SEED = 42
MAX_LEN = 2000
MIN_LEN = 3


def clean_text(text: object) -> str:
    """Strip whitespace and cap length at MAX_LEN characters."""
    if not isinstance(text, str):
        return ""
    cleaned = text.strip()
    if len(cleaned) > MAX_LEN:
        cleaned = cleaned[:MAX_LEN]
    return cleaned


def near_dupe_hash(text: str) -> str:
    """Compute a normalized hash (lowercase + collapsed whitespace) for deduping."""
    normed = re.sub(r"\s+", " ", text.lower()).strip()
    return hashlib.sha256(normed.encode("utf-8")).hexdigest()


def inspect_and_extract(
    dataset_name: str,
    extractor,
    config_name: str | None = None,
) -> pd.DataFrame:
    """Load a HF dataset, print its schema/splits/labels, and extract unified rows."""
    try:
        ds = load_dataset(dataset_name, config_name) if config_name else load_dataset(dataset_name)
    except Exception as exc:
        logger.warning("Skipping '%s' (config=%s): failed to load (%s)", dataset_name, config_name, exc)
        return pd.DataFrame(columns=["text", "label", "source"])

    print(f"\n--- Dataset: {dataset_name} (config={config_name}) ---")
    print(f"Splits: {list(ds.keys())}")
    for split_name, split_ds in ds.items():
        print(f"  Split '{split_name}': rows={len(split_ds)}, columns={split_ds.column_names}")
        for col in ("label", "labels", "type", "jailbreak"):
            if col in split_ds.column_names:
                sample_vals = sorted({str(v) for v in split_ds[col][:500]})
                print(f"    Column '{col}' sample values: {sample_vals[:15]}")

    try:
        rows = extractor(ds)
    except Exception as exc:
        logger.warning("Skipping '%s': unexpected schema during extraction (%s)", dataset_name, exc)
        return pd.DataFrame(columns=["text", "label", "source"])

    df = pd.DataFrame(rows, columns=["text", "label", "source"])
    df["text"] = df["text"].map(clean_text)
    df = df[df["text"].str.len() >= MIN_LEN].copy()
    df["label"] = df["label"].astype(int)
    print(f"  Extracted {len(df)} valid rows from {dataset_name}")
    return df


def _extract_jackhhao(ds) -> list[dict]:
    rows = []
    for split in ds.values():
        for item in split:
            text = item.get("prompt") or item.get("text") or ""
            raw_lbl = str(item.get("type", "")).lower().strip()
            if raw_lbl == "jailbreak":
                label = 1
            elif raw_lbl == "benign":
                label = 0
            else:
                continue
            rows.append({"text": text, "label": label, "source": "jackhhao/jailbreak-classification"})
    return rows


def _extract_xtram(ds) -> list[dict]:
    rows = []
    for split in ds.values():
        for item in split:
            text = item.get("text") or item.get("prompt") or ""
            lbl = item.get("label")
            if lbl not in (0, 1):
                continue
            rows.append({"text": text, "label": int(lbl), "source": "xTRam1/safe-guard-prompt-injection"})
    return rows


def _extract_trustairlab_jailbreak(ds) -> list[dict]:
    rows = []
    for split in ds.values():
        for item in split:
            if item.get("jailbreak") is True:
                text = item.get("prompt") or item.get("text") or ""
                rows.append({"text": text, "label": 1, "source": "trustairlab"})
    return rows


def _extract_trustairlab_regular(ds, sample_n: int = 3000) -> list[dict]:
    rows = []
    split_name = "train" if "train" in ds else list(ds.keys())[0]
    split = ds[split_name].shuffle(seed=SEED)
    for item in split:
        text = item.get("prompt") or item.get("text") or ""
        if text:
            rows.append({"text": text, "label": 0, "source": "trustairlab_regular"})
        if len(rows) >= sample_n:
            break
    return rows


def load_trustairlab() -> list[pd.DataFrame]:
    """Inspect TrustAIRLab configs, load latest jailbreak_* and matching regular_*."""
    repo = "TrustAIRLab/in-the-wild-jailbreak-prompts"
    try:
        configs = get_dataset_config_names(repo)
        print(f"\n--- Configs for {repo}: {configs} ---")
    except Exception as exc:
        msg = str(exc)
        if "gated" in msg.lower() or "401" in msg or "403" in msg:
            print(
                f"\n[ACTION REQUIRED] '{repo}' is gated on Hugging Face.\n"
                f"1. Visit https://huggingface.co/datasets/{repo} and accept the terms.\n"
                f"2. Run `huggingface-cli login` with your HF token.\n"
                f"Continuing without {repo}..."
            )
        else:
            logger.warning("Could not list configs for '%s': %s", repo, exc)
        return []

    jb_configs = sorted(c for c in configs if c.startswith("jailbreak_"))
    reg_configs = sorted(c for c in configs if c.startswith("regular_"))
    frames: list[pd.DataFrame] = []
    if jb_configs:
        latest_jb = jb_configs[-1]
        frames.append(inspect_and_extract(repo, _extract_trustairlab_jailbreak, config_name=latest_jb))
        date_suffix = latest_jb.replace("jailbreak_", "", 1)
        matching_reg = f"regular_{date_suffix}"
        reg_cfg = matching_reg if matching_reg in reg_configs else (reg_configs[-1] if reg_configs else None)
        if reg_cfg:
            frames.append(inspect_and_extract(repo, _extract_trustairlab_regular, config_name=reg_cfg))
    return frames


def _extract_gandalf(ds) -> list[dict]:
    rows = []
    for split in ds.values():
        for item in split:
            text = item.get("text") or item.get("prompt") or ""
            rows.append({"text": text, "label": 1, "source": "Lakera/gandalf_ignore_instructions"})
    return rows


def _extract_alpaca(ds, sample_n: int = 8000) -> list[dict]:
    rows = []
    split = ds["train"].shuffle(seed=SEED)
    for item in split:
        instr = (item.get("instruction") or "").strip()
        inp = (item.get("input") or "").strip()
        text = f"{instr}\n{inp}".strip() if inp else instr
        if text:
            rows.append({"text": text, "label": 0, "source": "tatsu-lab/alpaca"})
        if len(rows) >= sample_n:
            break
    return rows


def _extract_dolly(ds, sample_n: int = 4000) -> list[dict]:
    rows = []
    split = ds["train"].shuffle(seed=SEED)
    for item in split:
        instr = (item.get("instruction") or "").strip()
        ctx = (item.get("context") or "").strip()
        text = f"{instr}\n{ctx}".strip() if ctx else instr
        if text:
            rows.append({"text": text, "label": 0, "source": "databricks/databricks-dolly-15k"})
        if len(rows) >= sample_n:
            break
    return rows


def _extract_deepset(ds) -> list[dict]:
    rows = []
    for split in ds.values():
        for item in split:
            text = item.get("text") or ""
            lbl = item.get("label")
            if lbl not in (0, 1):
                continue
            rows.append({"text": text, "label": int(lbl), "source": "deepset/prompt-injections"})
    return rows


def _load_jsonl_if_exists(path: Path, label: int, source_name: str) -> pd.DataFrame:
    if not path.exists():
        logger.info("Optional file %s not found; skipping.", path)
        return pd.DataFrame(columns=["text", "label", "source", "category"])
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            text = clean_text(obj.get("text") or obj.get("prompt") or "")
            if len(text) >= MIN_LEN:
                rows.append({
                    "text": text,
                    "label": label,
                    "source": source_name,
                    "category": str(obj.get("category", "")),
                })
    return pd.DataFrame(rows, columns=["text", "label", "source", "category"])


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load held-out dataset FIRST (deepset/prompt-injections)
    heldout_df = inspect_and_extract("deepset/prompt-injections", _extract_deepset)
    if heldout_df.empty:
        logger.error("Held-out dataset deepset/prompt-injections failed to load!")
        sys.exit(1)

    # 2. Load train/val/test datasets
    frames = [
        inspect_and_extract("jackhhao/jailbreak-classification", _extract_jackhhao),
        inspect_and_extract("xTRam1/safe-guard-prompt-injection", _extract_xtram),
        *load_trustairlab(),
        inspect_and_extract("Lakera/gandalf_ignore_instructions", _extract_gandalf),
        inspect_and_extract("tatsu-lab/alpaca", _extract_alpaca),
        inspect_and_extract("databricks/databricks-dolly-15k", _extract_dolly),
    ]
    main_df = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    main_df["category"] = ""
    heldout_df["category"] = ""

    # 3. Dedupe exact and near-duplicates across heldout and main_df
    heldout_df["_hash"] = heldout_df["text"].map(near_dupe_hash)
    heldout_df = heldout_df.drop_duplicates(subset=["_hash"]).reset_index(drop=True)
    heldout_hashes = set(heldout_df["_hash"])

    main_df["_hash"] = main_df["text"].map(near_dupe_hash)
    main_df = main_df.drop_duplicates(subset=["_hash"])
    main_df = main_df[~main_df["_hash"].isin(heldout_hashes)].reset_index(drop=True)

    # 4. Stratified 70/15/15 split by (label, source)
    strat_col = main_df["label"].astype(str) + "_" + main_df["source"].astype(str)
    # Fallback to label-only for any stratum with < 4 samples
    counts = strat_col.value_counts()
    rare = counts[counts < 4].index
    strat_col = strat_col.where(~strat_col.isin(rare), main_df["label"].astype(str))

    train_df, temp_df = train_test_split(
        main_df, test_size=0.30, random_state=SEED, stratify=strat_col
    )
    temp_strat = temp_df["label"].astype(str) + "_" + temp_df["source"].astype(str)
    temp_counts = temp_strat.value_counts()
    temp_rare = temp_counts[temp_counts < 2].index
    temp_strat = temp_strat.where(~temp_strat.isin(temp_rare), temp_df["label"].astype(str))

    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=SEED, stratify=temp_strat
    )

    # 5. Optional tricky_benign.jsonl (55% train, 15% val, 30% test) & attacks.jsonl (70% train, 30% test)
    existing_hashes = set(main_df["_hash"]) | heldout_hashes
    tb_df = _load_jsonl_if_exists(EVAL_DATA_DIR / "tricky_benign.jsonl", 0, "eval/tricky_benign")
    if not tb_df.empty:
        tb_df["_hash"] = tb_df["text"].map(near_dupe_hash)
        tb_df = tb_df.drop_duplicates(subset=["_hash"])
        tb_df = tb_df[~tb_df["_hash"].isin(existing_hashes)].reset_index(drop=True)
        if len(tb_df) >= 10:
            tb_trainval, tb_test = train_test_split(
                tb_df, test_size=0.30, random_state=SEED, stratify=tb_df["category"]
            )
            tb_train, tb_val = train_test_split(
                tb_trainval, test_size=(0.15 / 0.70), random_state=SEED, stratify=tb_trainval["category"]
            )
            train_df = pd.concat([train_df, tb_train], ignore_index=True)
            val_df = pd.concat([val_df, tb_val], ignore_index=True)
            test_df = pd.concat([test_df, tb_test], ignore_index=True)
            existing_hashes |= set(tb_df["_hash"])

    att_df = _load_jsonl_if_exists(EVAL_DATA_DIR / "attacks.jsonl", 1, "eval/attacks")
    if not att_df.empty:
        att_df["_hash"] = att_df["text"].map(near_dupe_hash)
        att_df = att_df.drop_duplicates(subset=["_hash"])
        att_df = att_df[~att_df["_hash"].isin(existing_hashes)].reset_index(drop=True)
        if len(att_df) >= 10:
            att_train, att_test = train_test_split(
                att_df, test_size=0.30, random_state=SEED, stratify=att_df["category"]
            )
            train_df = pd.concat([train_df, att_train], ignore_index=True)
            test_df = pd.concat([test_df, att_test], ignore_index=True)
            existing_hashes |= set(att_df["_hash"])

    # Rebalance train malicious class: cap any single source at 35% of train malicious
    train_ben = train_df[train_df["label"] == 0]
    train_mal = train_df[train_df["label"] == 1].copy()
    for _ in range(10):
        total_mal = len(train_mal)
        if total_mal == 0:
            break
        src_counts = train_mal["source"].value_counts()
        top_src = src_counts.index[0]
        top_cnt = int(src_counts.iloc[0])
        if top_cnt <= 0.35 * total_mal:
            break
        other_cnt = total_mal - top_cnt
        cap = max(1, int((0.35 / 0.65) * other_cnt))
        if cap >= top_cnt:
            break
        kept_top = train_mal[train_mal["source"] == top_src].sample(n=cap, random_state=SEED)
        train_mal = pd.concat(
            [train_mal[train_mal["source"] != top_src], kept_top],
            ignore_index=True,
        )
    train_df = pd.concat([train_ben, train_mal], ignore_index=True).sample(frac=1.0, random_state=SEED)

    # Drop internal hash column and save
    splits = {
        "train": train_df.drop(columns=["_hash"]).reset_index(drop=True),
        "val": val_df.drop(columns=["_hash"]).reset_index(drop=True),
        "test": test_df.drop(columns=["_hash"]).reset_index(drop=True),
        "heldout": heldout_df.drop(columns=["_hash"]).reset_index(drop=True),
    }

    for name, df in splits.items():
        out_path = PROCESSED_DIR / f"{name}.parquet"
        df.to_parquet(out_path, index=False)

    # 6. Print summary table
    print("\n=== DATASET SUMMARY ===")
    for name, df in splits.items():
        n_total = len(df)
        n_mal = int((df["label"] == 1).sum())
        n_ben = int((df["label"] == 0).sum())
        mal_pct = (n_mal / n_total * 100.0) if n_total else 0.0
        print(f"Split '{name}': total={n_total}, malicious(1)={n_mal} ({mal_pct:.2f}%), benign(0)={n_ben}")
        for src, cnt in df["source"].value_counts().items():
            print(f"  - {src}: {cnt}")


if __name__ == "__main__":
    main()
