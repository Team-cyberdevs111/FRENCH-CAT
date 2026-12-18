# FRENCH CAT

Real-time **Prompt Injection & Jailbreak Firewall** with layered detection, cascade routing, borderline LLM judging, and output canary/n-gram protection.

## Architecture

```mermaid
flowchart LR
    U[User Prompt] --> N[Normalizer\nNFKC, zero-width, leetspeak,\nBase64/Hex/ROT13]
    N --> R[Rules Layer\nWeighted Regex + Hard Override]
    R -->|weight >= 0.80| B[BLOCK]
    R --> C[Classifier Layer\nDeBERTa v3 Small or TF-IDF fallback]
    C -->|score in cascade band| S[Similarity Layer\nMultilingual MiniLM + FAISS + LRU]
    C -->|outside band| F[Weighted Fusion]
    S --> F
    F -->|"< t1"| A[ALLOW]
    F -->|"> t2"| B
    F -->|"[t1, t2]"|     J[Optional Groq LLM Judge\ntemp=0, 3s timeout, cached]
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

## Trained model setup

FRENCH CAT uses the DeBERTa v3 Small checkpoint by default for prompt classification. OpenRouter handles assistant replies. The optional Groq judge reviews borderline scores.

Git excludes the model files and processed datasets. On a new machine, provision the following trusted artifacts in the backend directory before starting FastAPI.

| Path | Purpose |
| --- | --- |
| `models/transformer/` | Copy the entire directory, including model.safetensors, config.json, tokenizer files and threshold.json. |
| `models/attack.index`, `models/attack_meta.json`, `models/benign.index` | Matching FAISS indexes and metadata for the multilingual MiniLM encoder. |
| `models/baseline.joblib` | TF-IDF fallback trained with scikit-learn 1.9.1. |
| `data/processed/`, `eval/data/`, `models/idx_*/` | Training splits, evaluation samples and alternate index sets for offline evaluation. |

The similarity layer uses `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`. Allow the initial download or prepopulate the Hugging Face cache for the account running FastAPI. Keep the encoder and indexes paired.

Check `GET /health` for `models.classifier` (active artifact), `models.classifier_requested` (configuration) and `models.similarity`. A transformer deployment should report `transformer:transformer`. If checkpoint loading fails, check for a fallback to `tfidf:baseline.joblib`. Both `/scan` and `/chat` include `classifier_backend` when the classifier ran. The classifier threshold in `threshold.json` controls the individual layer flag. Project thresholds apply to the fused risk score.

Optional `OUTPUT_GUARD_PROTECTED_TERMS` accepts comma-separated phrases that trigger case-insensitive redaction in inspected replies.

## Run the API on Windows

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env and set OPENROUTER_API_KEY for Assistant chat.
# Set GROQ_API_KEY only if enabling the optional scan LLM judge.
alembic upgrade head
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

The API applies pending Alembic migrations during startup. The explicit migration
command is useful for deployment checks. Keep all provider credentials in this
backend `.env`; never add them to a `VITE_*` variable.

Set `ENVIRONMENT` explicitly to `development`, `test`, `staging`, or `production`.
Startup refuses an unset or unknown value. Staging and production also require
a non-placeholder `SESSION_SECRET` of at least 32 characters. Auth cookies use
the `Secure` attribute outside explicit local development, and OTPs are never
written to logs when SMTP is unavailable outside development.

Email/password registration requires SMTP in production. Google and Discord
sign-in become available after setting their client ID, secret, and exact
callback URL in `.env`, then adding those callback URLs to each provider's
console. Stripe checkout requires valid price IDs and signed webhook setup;
missing configuration fails explicitly without granting an entitlement.

## PHP PHPMailer service

The project has no Composer manifest or Composer executable, and its only
existing PHP file (`payments.php`) is a retired endpoint. The active account,
verification-code, password-reset, and contact flows are in the FastAPI service;
auth email delivery there continues to use Python SMTP. PHPMailer is provided
as a reusable PHP service and does not create a second PHP authentication flow.
The PHP service does not create or persist tokens; callers must generate
cryptographically random tokens, store only their hashes, apply their own
request rate limits and CSRF checks, and build action links from a configured
HTTPS site URL rather than an untrusted request `Host` header.

The official PHPMailer 7.5.0 source is vendored under `vendor/PHPMailer/phpmailer`
for hosts without Composer. PHP callers can include
`includes/Mailer.php` and use `Mailer::fromEnvironment()->send(...)` or its
verification/password notification helpers. HTML templates have plain-text
alternatives. To use an optional logo, set `MAIL_LOGO_URL` to its absolute
HTTPS URL.

Example call:

```php
use FrenchCat\Mail\Mailer;

require_once __DIR__ . '/includes/Mailer.php';
$result = Mailer::sendFromEnvironment(
    $recipient,
    'Verify your FRENCH CAT email',
    'Open the verification link to confirm your email.',
    '<p>Open the verification link to confirm your email.</p>'
);
if (!$result->isSuccessful()) {
    // Handle the safe error code; do not print SMTP diagnostics to a response.
}
```

Set these server-side values for Gmail. The active FastAPI auth flow needs the
`SMTP_*` values; the PHP service uses `MAIL_FROM_*` and accepts the legacy
`BREVO_SMTP_*` names as fallbacks. Keep both sets consistent.
`SMTP_PASSWORD` must be a Google App Password (not a regular account password
or a Brevo SMTP/API key), and the sender address must match the Gmail account:
Set `CONTACT_NOTIFICATION_EMAIL` to receive contact-form submissions. They are
stored even if the notification cannot be delivered.

```env
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_USERNAME=
SMTP_PASSWORD=
SMTP_FROM_EMAIL=
SMTP_USE_TLS=true
CONTACT_NOTIFICATION_EMAIL=
BREVO_SMTP_USERNAME=
BREVO_SMTP_PASSWORD=
MAIL_FROM_ADDRESS=
MAIL_FROM_NAME=FRENCH CAT
MAIL_LOGO_URL=
SMTP_TEST_TO=
SMTP_DIAGNOSTIC_TOKEN=
```

PHPMailer uses the configured host on port 587 with authentication and
STARTTLS. The legacy `BREVO_SMTP_*` names remain supported as fallbacks, but
when using Gmail they must contain Gmail credentials, not Brevo credentials.
For local CLI/loopback development, the mailer reads only its SMTP-related
keys from `backend/.env` when that file is outside the public document root;
PHP's `parse_ini_file()` is not used. In production, provide environment
variables or a PHP configuration file outside the public web root. The
optional `FRENCH_CAT_MAIL_CONFIG` variable can point to that file; it must
return an array using the same key names. A template with placeholders is at
`docs/mail-secrets.example.php`; never put real credentials in the repository.

For XAMPP, configure the variables in Apache's server configuration (for
example, a protected virtual-host configuration) and restart Apache, or place
the returned-array config file outside `htdocs`. Do not put SMTP secrets in
JavaScript, HTML, a public PHP file, or `.env.example`.

For InfinityFree, upload the vendored `vendor/phpmailer/phpmailer/src` files
with the PHP application; Composer is not needed on the host. The default
private config-file location is beside the document root as
`french-cat-mail-secrets.php`. If the account cannot store that file outside
the public root and cannot supply environment variables, there is no safe
credential configuration available for this service.

The CLI diagnostic sends exactly one message to `SMTP_TEST_TO` when the
credentials pass validation. It reports SMTP acceptance, not guaranteed inbox
delivery:

```powershell
php tools/test_smtp.php
```

The same script is an HTTP diagnostic endpoint: POST to it from local
development, or provide `X-SMTP-Diagnostic-Token` matching the server-side
`SMTP_DIAGNOSTIC_TOKEN`. It sends only to `SMTP_TEST_TO`, is limited to one
attempt per minute, and never returns SMTP transcripts or credentials. Local
development logs only SMTP server responses to the PHP error log; debugging is
disabled outside local development.

On XAMPP, enable `extension=openssl` (and preferably `extension=mbstring`) in
the active PHP `php.ini`, restart Apache, then rerun the CLI diagnostic.
Confirm outbound port 587 access from InfinityFree before enabling delivery.
The existing FastAPI registration, verification, and password-recovery flows
remain Python SMTP flows and use the generic `SMTP_*` settings; PHPMailer does
not replace that authentication system. Gmail auth rejects Brevo credentials
before connecting, requires matching sender/login addresses and STARTTLS, and
the resend/recovery endpoints keep generic responses to prevent account
enumeration.

The existing Assistant sends chat through the backend to OpenRouter. Configure
these backend variables; do not put the API key in frontend environment files:

```env
OPENROUTER_API_KEY=
OPENROUTER_MODEL=openai/gpt-4o
OPENROUTER_SITE_URL=http://localhost:5173
OPENROUTER_SITE_NAME=FRENCH CAT
OPENROUTER_TIMEOUT=60
OPENROUTER_TEMPERATURE=0.2
OPENROUTER_MAX_OUTPUT_TOKENS=2048
```

The FastAPI `/chat` endpoint runs the prompt scan, includes conversation context,
calls OpenRouter asynchronously, checks the response with OutputGuard, and saves
completed turns. Provider errors fail explicitly and usage metadata records only
token counts returned by OpenRouter. Groq remains an optional provider for the
separate borderline scan LLM judge; it is no longer used for Assistant replies.

The detection API reports `degraded` when optional model artifacts are missing.
It continues with available rule-based protection and does not claim that absent
model layers are loaded. See [docs/API_CONTRACT.md](docs/API_CONTRACT.md) for
`/health`, `/scan`, and `/chat` schemas.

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
    R --> C[Classifier Layer\nDeBERTa v3 Small or TF-IDF fallback]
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

```powershell
Set-Location backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
# Set OPENROUTER_API_KEY in .env to enable Assistant chat.
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

See [docs/API_CONTRACT.md](docs/API_CONTRACT.md) for `/health`, `/scan`, and `/chat` schemas.

See [French Cat Policy Handbook](../assets/FRENCH_CAT_Policy_Handbook_Blue.pdf) for guidance through our Terms and Conditions.
