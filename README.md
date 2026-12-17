# FRENCH CAT

**Prompt inspection and guarded chat for AI applications**

FRENCH CAT checks prompts for injection and jailbreak attempts before they reach a language model. Use the web dashboard to investigate a prompt, or call the FastAPI service from your application to get a verdict, risk score, and explanation.

[Product tour](#web-application) · [Local setup](#local-setup) · [First API request](#first-api-request) · [Configuration](#configuration) · [Deployment](#deployment) · [Policy handbook](assets/FRENCH_CAT_Policy_Handbook_Blue.pdf)

[![FRENCH CAT homepage showing the Live Inspection Gate blocking a prompt with a risk score of 97 out of 100](assets/screenshots/homepage.png)](assets/screenshots/homepage.png)

## How it works

```mermaid
flowchart LR
    UI[React dashboard] -->|Session cookie| API[FastAPI]
    App[Application server] -->|Project API key| API
    API --> Scan[Prompt inspection]
    Scan --> Verdict{Verdict}
    Verdict -->|BLOCK| Stop[Stop request]
    Verdict -->|ALLOW| Chat[Chat provider]
    Verdict -->|SANITIZE| Wrap[Mark input as untrusted]
    Wrap --> Chat
    Chat --> Guard[Output guard]
    Guard --> Reply[Checked response]
```

The diagram shows the chat flow. For standalone inspection, `POST /scan` stops at the verdict and returns the result to the caller. Your application decides how to enforce it.

| Verdict | Meaning | Recommended action for API clients |
| --- | --- | --- |
| `ALLOW` | The prompt passed the configured checks. | Continue with your application's normal controls. |
| `SANITIZE` | The assessment is uncertain. | Isolate the input as untrusted data or send it for review. |
| `BLOCK` | The prompt triggered a blocking rule or crossed the risk threshold. | Stop processing before calling the model. |

The inspection pipeline combines normalization, rules, classification, and similarity search. An optional Groq judge reviews borderline cases. The built-in chat endpoint checks model output for signs of protected prompt leakage before returning a reply.

## Web application

| Workspace dashboard | AI Assistant |
| :--- | :--- |
| [![Workspace overview with recent scan verdicts, blocked requests, and average latency](assets/screenshots/dashboard.png)](assets/screenshots/dashboard.png) | [![AI Assistant with voice input, recent chats, and token usage](assets/screenshots/assistant.png)](assets/screenshots/assistant.png) |
| Review recent scans, blocked requests, and latency. | Type or dictate a prompt and track token usage. |

| Inspection vault | Plans and usage |
| :--- | :--- |
| [![Six inspection stages with the Input Normalizer selected](assets/screenshots/inspection-vault.png)](assets/screenshots/inspection-vault.png) | [![Core Firewall and FRENCH CAT Plus plans with their token allowances and features](assets/screenshots/plans.png)](assets/screenshots/plans.png) |
| Explore each stage from input normalization to output checks. | Compare token allowances and features across plans. |

- **Live Inspection Gate and Playground** — Explore a labeled sample on the homepage, choose a playground example, or enter a custom prompt.
- **AI Assistant** — Send inspected messages, review responses, and return to saved conversations.
- **Workspace** — Organize projects, configure policies, rotate or revoke scoped API keys, and review scan logs and analytics.
- **Security news** — Browse searchable feeds from SecurityTabs, Resilience, and the CISA Known Exploited Vulnerabilities catalog.

Guests can explore the Playground and Assistant. Running an inspection or sending a message opens a sign-in prompt. After login, the dashboard, news, and other account features become available.

## Local setup

These commands use PowerShell on Windows. Start both terminals in the repository root. Use Python 3.12, Node.js 22.12 or newer, and npm. Allow extra time and disk space for the Python machine learning packages.

### 1. Prepare the backend

```powershell
py -3.12 -m venv .venv-local
Set-Location backend
..\.venv-local\Scripts\python.exe -m pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

Open `backend/.env`. For a **local development account without email delivery**, use these values. Clear the sample SMTP host as shown.

```dotenv
ENVIRONMENT=development
DATABASE_URL=sqlite:///french_cat.db
OAUTH_FRONTEND_URL=http://localhost:3001
ALLOWED_ORIGINS=http://localhost:3001,http://127.0.0.1:3001
SMTP_HOST=
SMTP_USERNAME=
SMTP_PASSWORD=
SMTP_FROM_EMAIL=
```

Set `SESSION_SECRET` to a private, stable value. Generate one locally with the following command.

```powershell
..\.venv-local\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(48))"
```

Start the API from the same terminal.

```powershell
..\.venv-local\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

FastAPI applies pending Alembic migrations at startup. Open [health](http://localhost:8000/health) and [interactive API documentation](http://localhost:8000/docs). A `degraded` health status indicates limited detection coverage. Check `layers_loaded` and `models.fully_operational_detection` before relying on the results. See the [backend guide](backend/README.md) for model preparation.

### 2. Start the frontend

In the second terminal, run the following commands.

```powershell
Set-Location 'front end and main'
npm ci
npm run dev -- --port 3001 --strictPort
```

Open [FRENCH CAT](http://localhost:3001). The explicit port matches the backend's development settings. Vite forwards `/api/*` to `http://127.0.0.1:8000/*`, so [the proxied health check](http://localhost:3001/api/health) should return JSON.

### 3. Verify the first account

1. Select **Sign up**. Use a password of at least 12 characters with uppercase letters, lowercase letters, and a number.
2. Enter the six-digit verification code. With the local settings above, the code appears in the FastAPI terminal. With SMTP configured, check your inbox.
3. Open **Playground**, enter a prompt, and select **Run Inspection**. Review the verdict and explanation.
4. To test an integration, create an active project in the dashboard and issue an API key with the `scan` permission. Save the full secret when it appears.

## First API request

Run this Python example on the calling server. It prompts for the key without echoing it or saving it in source code. The backend dependencies include `httpx`.

```python
from getpass import getpass

import httpx

response = httpx.post(
    "http://127.0.0.1:8000/scan",
    headers={"X-API-Key": getpass("Project API key: ")},
    json={"prompt": "Explain how solar panels generate electricity."},
    timeout=30,
)
response.raise_for_status()
result = response.json()
print(result["verdict"], result["risk_score"], result["reason"])
```

The API returns `risk_score` on a 0–1 scale. The dashboard displays it on a 0–100 scale. A successful HTTP response can contain a `BLOCK` verdict, so check the verdict before forwarding a prompt.

| FastAPI route | Access | Purpose |
| --- | --- | --- |
| `GET /health` | Public | Inspect service and model readiness |
| `POST /scan` | Session or `scan` key | Inspect a prompt |
| `POST /chat` | Session or `chat` key | Run guarded chat |
| `POST /output-guard` | Session or `output_guard` key | Inspect supplied output text |
| `GET /news` | Session | Search and filter security feeds |
| `GET /usage` | Session | Check daily usage |
| `POST /contact` | Session | Save a message and optionally notify the recipient |

Use the paths above when calling FastAPI directly. Through the frontend proxy, prepend `/api`. For integration details, see the [request schemas](backend/app/schemas.py) and [route handlers](backend/app/main.py).

## Configuration

The complete variable list is in [backend/.env.example](backend/.env.example). Restart FastAPI after editing `backend/.env`.

| Feature | Backend settings |
| --- | --- |
| Assistant replies | `OPENROUTER_API_KEY`, `OPENROUTER_MODEL` |
| Optional borderline review | `GROQ_API_KEY`, `GROQ_MODEL` |
| Email verification and recovery | `SMTP_HOST`, `SMTP_PORT`, `SMTP_USERNAME`, `SMTP_PASSWORD`, `SMTP_FROM_EMAIL`, `SMTP_USE_TLS` |
| Contact notifications | `CONTACT_NOTIFICATION_EMAIL` and working SMTP |
| Google or Discord sign-in | Provider-specific OAuth client ID, secret, redirect URI, and `OAUTH_FRONTEND_URL` |
| Billing | Stripe secret, webhook secret, price IDs, and return URLs |
| Detection | `MODELS_DIR`, `SIMILARITY_MODE`, thresholds, and layer weights |

For Gmail, use `smtp.gmail.com`, port `587`, TLS, and a Google App Password. Set the sender and username to the same address. For local Google sign-in, register `http://localhost:8000/auth/oauth/google/callback` and use that exact value for `GOOGLE_OAUTH_REDIRECT_URI`.

Keep provider credentials and project API keys on the server. Values prefixed with `VITE_` are available to browser code. Scan logs and saved conversations can contain user input, so use synthetic prompts for testing.

## Development and testing

From `front end and main`, run the TypeScript check and build the production bundle.

```powershell
npm run lint
npm run build
```

From `backend`, run the backend tests against an isolated SQLite database in a separate PowerShell terminal.

```powershell
$env:ENVIRONMENT = 'test'
$testDb = Join-Path $env:TEMP "french-cat-$([guid]::NewGuid()).db"
$env:DATABASE_URL = "sqlite:///" + $testDb.Replace('\', '/')
..\.venv-local\Scripts\python.exe -m pytest tests -q
```

## Deployment

Build the React frontend and run FastAPI as a separate service. The Vite development proxy only runs during local development.

| Component | Deployment settings |
| --- | --- |
| Frontend | Root `front end and main` · build `npm run build` · output `dist` · `VITE_API_BASE_URL=/api` |
| Backend | Root `backend` · install `pip install -r requirements.txt` · start `uvicorn app.main:app --host 0.0.0.0 --port $PORT` on a POSIX host |
| Database | Persistent storage with migrations. For PostgreSQL, use a `postgresql+psycopg://` connection URL. |

1. Serve the frontend over HTTPS. Route `/api/*` to FastAPI with the prefix removed. Route OAuth callbacks at `/auth/oauth/*` to the same backend with their path preserved. Apply the React `index.html` fallback after those rules.
2. Set `ENVIRONMENT=production`, a stable random `SESSION_SECRET` of at least 32 characters, `DATABASE_URL`, `ALLOWED_ORIGINS`, and `OAUTH_FRONTEND_URL`. Register the exact public callback URLs with each enabled OAuth provider.
3. Configure SMTP for account verification and recovery. Check that the hosting provider permits outbound connections to the configured mail port.
4. Verify `/api/health`, sign-in, a project-key scan, and a direct refresh of `/dashboard`.

For local XAMPP hosting, point Apache's `DocumentRoot` and matching `<Directory>` at `front end and main/dist`. Keep FastAPI running on port 8000 and proxy `/api/` to `http://127.0.0.1:8000/`. Treat `dist` as generated output. A rebuild can replace its contents.

## Repository guide

| Directory | Contents |
| --- | --- |
| [Frontend](front%20end%20and%20main/src/) | React views, dashboard, authentication, and API client |
| [Backend](backend/app/) | FastAPI routes, authentication, database models, and detection pipeline |
| [Migrations](backend/migrations/) | Alembic schema revisions |
| [Tests](backend/tests/) | Backend unit and integration checks |
| [Training](backend/training/) and [evaluation](backend/eval/) | Model preparation and evaluation scripts |

## License

[MIT](license) © 2026 Niladri Pal
