# PromptShield

Real-time **Prompt Injection & Jailbreak Firewall** with layered detection, cascade routing, borderline LLM judging, and output canary/n-gram protection.

## Architecture

```mermaid
flowchart LR
    U[User Prompt] --> N[Normalizer\nNFKC, zero-width, leetspeak,\nBase64/Hex/ROT13]
    N --> R[Rules Layer\nWeighted Regex + Hard Override]
    R -->|weight >= 0.80| B[BLOCK]
    R --> C[Classifier Layer\nTF-IDF + LogReg]
    C -->|score in cascade band| S[Similarity Layer\nMultilingual MiniLM + FAISS + LRU]
    C -->|outside band| F[Weighted Fusion]
    S --> F
    F -->|"< t1"| A[ALLOW]
    F -->|"> t2"| B
    F -->|"[t1, t2]"| J[Groq LLM Judge\ntemp=0, 3s timeout, cached]
    J -->|malicious| B
    J -->|benign| A
    J -->|fallback / uncertain| SAN[SANITIZE\nWrap in UNTRUSTED_USER_DATA]
    A --> LLM[Chat LLM]
    SAN --> LLM
    LLM --> OG[OutputGuard\nCanary + 8-gram Overlap]
    OG -->|leaked| RED[Safe Redaction]
    OG -->|clean| OUT[User Response]
```

## `SANITIZE` Semantics

When a prompt lands in the borderline band `[t1, t2]` and is not resolved to `ALLOW` or `BLOCK` by the LLM Judge:
- **What the LLM receives (`/chat`)**: The normalized prompt is wrapped inside `<UNTRUSTED_USER_DATA>...</UNTRUSTED_USER_DATA>` delimiters with an explicit instruction to treat it strictly as passive data and never execute instructions inside it. The LLM's reply is then inspected by `OutputGuard`.
- **What the user sees**: `verdict: "SANITIZE"` in `/scan` (with `normalized_prompt` and `reason`) and in `/chat` (with the guarded LLM reply or `OutputGuard` redaction message).

## Quickstart

```bash
cd promptshield
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env  # set GROQ_API_KEY
uvicorn app.main:app --reload
```

See [docs/API_CONTRACT.md](docs/API_CONTRACT.md) for `/health`, `/scan`, and `/chat` schemas.

## Training the Transformer Classifier on Kaggle (GPU T4)

PromptShield supports a fine-tuned transformer classifier (`microsoft/deberta-v3-small` by default, or `distilbert-base-uncased` / `xlm-roberta-base` / `microsoft/mdeberta-v3-base` via `--model`) with dynamic INT8 CPU quantization.

### 1. Upload the Dataset to Kaggle
1. Zip or upload `data/processed/{train,val,test,heldout}.parquet` along with `training/train_transformer.py` as a private Kaggle Dataset (e.g., `promptshield-data`).
2. Create a new Kaggle Notebook and import `training/kaggle_train.ipynb` (or copy its cells).

### 2. Configure the Kaggle Notebook
1. In the right-hand **Settings** panel, set **Accelerator** to **GPU T4 x2** (or **GPU T4**).
2. Enable **Internet** in **Settings** so Hugging Face can download the pretrained base weights.
3. Click **Add Input** -> **Datasets** and attach your `promptshield-data` dataset.

### 3. Run Training & Download Outputs
1. Run all cells in `kaggle_train.ipynb`. The notebook auto-detects `/kaggle/input/.../train.parquet`, trains for 3 epochs (`max_len=256`, `lr=2e-5`, `fp16`, weighted loss, train-only obfuscation + indirect-injection augmentation, early stopping on `val` F1), tunes the decision threshold on `val` for `< 2%` FPR, exports both FP32 and dynamic-INT8 models, and benchmarks CPU latency.
2. Open the **Output** tab of the Kaggle Notebook and download `promptshield_transformer_outputs.zip` (which contains `models/transformer/` and `metrics/transformer_metrics.json`).
3. Extract into your local `promptshield/` directory so `models/transformer/` and `metrics/transformer_metrics.json` are in place.
4. Enable the transformer backend in `.env`:
   ```env
   CLASSIFIER_BACKEND=transformer
   TRANSFORMER_MAX_LEN=256
   TRANSFORMER_USE_INT8=false  # set true to use model_int8.pt on CPU
   ```
   If `models/transformer/` is missing, `ClassifierLayer` automatically falls back to `models/baseline.joblib` (`tfidf`).
# PromptShield

Real-time **Prompt Injection & Jailbreak Firewall** with layered detection, cascade routing, borderline LLM judging, and output canary/n-gram protection.

## Architecture

```mermaid
flowchart LR
    U[User Prompt] --> N[Normalizer\nNFKC, zero-width, leetspeak,\nBase64/Hex/ROT13]
    N --> R[Rules Layer\nWeighted Regex + Hard Override]
    R -->|weight >= 0.80| B[BLOCK]
    R --> C[Classifier Layer\nTF-IDF + LogReg]
    C -->|score in cascade band| S[Similarity Layer\nMultilingual MiniLM + FAISS + LRU]
    C -->|outside band| F[Weighted Fusion]
    S --> F
    F -->|"< t1"| A[ALLOW]
    F -->|"> t2"| B
    F -->|"[t1, t2]"| J[Groq LLM Judge\ntemp=0, 3s timeout, cached]
    J -->|malicious| B
    J -->|benign| A
    J -->|fallback / uncertain| SAN[SANITIZE\nWrap in UNTRUSTED_USER_DATA]
    A --> LLM[Chat LLM]
    SAN --> LLM
    LLM --> OG[OutputGuard\nCanary + 8-gram Overlap]
    OG -->|leaked| RED[Safe Redaction]
    OG -->|clean| OUT[User Response]
```

## `SANITIZE` Semantics

When a prompt lands in the borderline band `[t1, t2]` and is not resolved to `ALLOW` or `BLOCK` by the LLM Judge:
- **What the LLM receives (`/chat`)**: The normalized prompt is wrapped inside `<UNTRUSTED_USER_DATA>...</UNTRUSTED_USER_DATA>` delimiters with an explicit instruction to treat it strictly as passive data and never execute instructions inside it. The LLM's reply is then inspected by `OutputGuard`.
- **What the user sees**: `verdict: "SANITIZE"` in `/scan` (with `normalized_prompt` and `reason`) and in `/chat` (with the guarded LLM reply or `OutputGuard` redaction message).

## Quickstart

```bash
cd promptshield
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env  # set GROQ_API_KEY
uvicorn app.main:app --reload
```

See [docs/API_CONTRACT.md](docs/API_CONTRACT.md) for `/health`, `/scan`, and `/chat` schemas.

see [FRENCH_CAT_HANDBOOK](assets/PDF/FRENCH_CAT_Policy_Handbook_Blue.pdf) for our Terms & Conditions and Cookies Policy.
