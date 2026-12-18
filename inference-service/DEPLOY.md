# Free demo deployment

Local runs default to local inference and SMTP. Keep the local database and environment file off the hosting services. Use a fresh Neon PostgreSQL database and a stable session secret for the online deployment.

## Inference

Create a free CPU Space named `FRENCH-CAT-Inference` in the same account as the private model. Set a random `INFERENCE_API_SECRET` (at least 32 characters) in Space secrets and the same value on Render. Set the Space secret `HF_TOKEN` to a read token scoped to the private `FRENCH-CAT-Firewall` model. Keep the publishing credential on your workstation. The optional `GROQ_API_KEY` is used only by the borderline judge.

From the repository root, authenticate with the Hugging Face CLI and run:

```powershell
.\.venv-local\Scripts\python.exe inference-service/publish.py --owner Cyberdevs0987
```

This publishes the nine allowlisted artifacts to the private model, pins the resulting commit, and uploads the Docker files and shared inference modules to the Space. If this creates the model for the first time, add the scoped read token after creation and restart the Space. Check its root for a ready response. The Space checks a bearer credential on both inspection and health calls.

## Application API

Use the root Render Blueprint or its equivalent free Python web service configuration. Set the exact Docker Space origin and use the Neon connection string with the `postgresql+psycopg://` scheme and TLS parameters intact. Startup runs migrations. Use `/live` for process health and `/health` for model readiness.

The Brevo HTTPS adapter needs a verified `SMTP_FROM_EMAIL` and `BREVO_API_KEY`. Contact notifications use `CONTACT_NOTIFICATION_EMAIL`. Set OpenRouter's key and use `openrouter/free` for demo chat. Leave Stripe disabled. Use individual service secrets, never a copy of the local .env file.

## Frontend

Import the deployment branch into Vercel with root `front end and main`. Track `deploy/free-cloud` for production. The frontend uses `/api` by default. Both API and OAuth rewrites in `front end and main/vercel.json` point to `https://french-cat-api.onrender.com`. For a different backend, update both destinations to your own HTTPS Render origin before deploying.

Use the stable Vercel origin for Render's `OAUTH_FRONTEND_URL` and `ALLOWED_ORIGINS`. Register that origin plus the callback path `/auth/oauth/google/callback` in the Google OAuth client and use the identical full callback URL for `GOOGLE_OAUTH_REDIRECT_URI`. Keep the OAuth client secret on Render.

Verify the public `/api/health`, sign-in, OTP, authenticated scan, and protected chat. Allow for cold starts on both services. An unavailable inspection service returns HTTP 503. Before inviting users, explain that inspection sends prompts to the Space, chat can send content to model providers, and the database saves scan logs and conversations.
