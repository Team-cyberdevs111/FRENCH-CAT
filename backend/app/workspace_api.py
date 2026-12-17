"""Authenticated account, workspace, billing, and contact endpoints."""

from datetime import datetime, timedelta, timezone
import logging
import re
import secrets
import smtplib
import time
from urllib.parse import urlencode

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import RedirectResponse
from sqlalchemy import case, func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.models import (
    ApiKey,
    AuthSession,
    ChatConversation,
    ChatMessage,
    ContactSubmission,
    OAuthIdentity,
    PaymentRecord,
    Project,
    ScanLog,
    SecurityPolicy,
    Subscription,
    User,
    VerificationCode,
)
from app.schemas import (
    ApiKeyRequest,
    ContactRequest,
    ConversationCreateRequest,
    CheckoutRequest,
    ForgotPasswordRequest,
    LoginRequest,
    PolicyRequest,
    ProfileUpdateRequest,
    ProjectRequest,
    RegisterRequest,
    ResetPasswordRequest,
    VerifyEmailRequest,
)
from app.security import (
    create_api_key,
    create_session,
    digest,
    has_expired,
    get_session_user,
    issue_otp,
    password_hasher,
    public_user,
    require_user,
    send_otp_email,
    send_notification_email,
    send_password_changed_email,
    utc_now,
)

logger = logging.getLogger(__name__)
router = APIRouter()
_rate_buckets: dict[str, list[float]] = {}
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_PERMISSIONS = {"scan", "chat", "output_guard", "admin"}


def rate_limit(request: Request, bucket: str, limit: int = 12) -> None:
    now = time.monotonic()
    address = request.client.host if request.client else "unknown"
    key = f"{bucket}:{address}"
    recent = [stamp for stamp in _rate_buckets.get(key, []) if now - stamp < 60]
    if len(recent) >= limit:
        raise HTTPException(status_code=429, detail="Too many requests. Please try again later.")
    recent.append(now)
    _rate_buckets[key] = recent


def set_session_cookie(response: Response, raw_token: str) -> None:
    response.set_cookie(
        settings.session_cookie_name,
        raw_token,
        httponly=True,
        secure=settings.environment.lower() != "development",
        samesite="lax",
        max_age=settings.session_ttl_hours * 3600,
        path="/",
    )


def _oauth_config(provider: str) -> tuple[str, str, str] | None:
    if provider == "google":
        values = (
            settings.google_oauth_client_id,
            settings.google_oauth_client_secret,
            settings.google_oauth_redirect_uri,
        )
    elif provider == "discord":
        values = (
            settings.discord_oauth_client_id,
            settings.discord_oauth_client_secret,
            settings.discord_oauth_redirect_uri,
        )
    else:
        raise HTTPException(status_code=404, detail="OAuth provider not supported.")
    return values if all(values) else None


@router.get("/auth/oauth/providers")
def oauth_providers():
    return {
        "google": _oauth_config("google") is not None,
        "discord": _oauth_config("discord") is not None,
    }


@router.get("/auth/oauth/{provider}")
def start_oauth(provider: str, request: Request):
    rate_limit(request, f"oauth-start-{provider}", 10)
    config = _oauth_config(provider)
    if not config:
        raise HTTPException(status_code=503, detail=f"{provider.title()} sign-in is not configured.")
    client_id, _, redirect_uri = config
    state = secrets.token_urlsafe(32)
    if provider == "google":
        authorization_url = "https://accounts.google.com/o/oauth2/v2/auth"
        scope = "openid email profile"
    else:
        authorization_url = "https://discord.com/oauth2/authorize"
        scope = "identify email"
    query = urlencode({
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": scope,
        "state": state,
    })
    response = RedirectResponse(f"{authorization_url}?{query}", status_code=302)
    response.set_cookie(
        f"fc_oauth_state_{provider}",
        state,
        httponly=True,
        secure=settings.environment.lower() != "development",
        samesite="lax",
        max_age=600,
        path="/auth/oauth",
    )
    return response


def _oauth_error_redirect(provider: str, code: str) -> RedirectResponse:
    target = f"{settings.oauth_frontend_url.rstrip('/')}/login?oauth_error={code}"
    response = RedirectResponse(target, status_code=303)
    response.delete_cookie(f"fc_oauth_state_{provider}", path="/auth/oauth")
    return response


@router.get("/auth/oauth/{provider}/callback")
async def finish_oauth(
    provider: str,
    request: Request,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
    db: Session = Depends(get_db),
):
    rate_limit(request, f"oauth-callback-{provider}", 20)
    config = _oauth_config(provider)
    if not config:
        raise HTTPException(status_code=503, detail="OAuth sign-in is not configured.")
    cookie_name = f"fc_oauth_state_{provider}"
    expected_state = request.cookies.get(cookie_name, "")
    if error or not code or not state or not expected_state or not secrets.compare_digest(state, expected_state):
        return _oauth_error_redirect(provider, "cancelled")

    client_id, client_secret, redirect_uri = config
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            token_response = await client.post(
                "https://oauth2.googleapis.com/token" if provider == "google" else "https://discord.com/api/oauth2/token",
                data={
                    "client_id": client_id,
                    "client_secret": client_secret,
                    "code": code,
                    "grant_type": "authorization_code",
                    "redirect_uri": redirect_uri,
                },
                headers={"Accept": "application/json"},
            )
            token_response.raise_for_status()
            token_data = token_response.json()
            if not isinstance(token_data, dict):
                raise ValueError("OAuth provider returned an invalid token response.")
            access_token = token_data.get("access_token")
            if not access_token:
                raise ValueError("OAuth provider returned no access token.")
            if provider == "google":
                profile_response = await client.get(
                    "https://openidconnect.googleapis.com/v1/userinfo",
                    headers={"Authorization": f"Bearer {access_token}"},
                )
            else:
                profile_response = await client.get(
                    "https://discord.com/api/users/@me",
                    headers={"Authorization": f"Bearer {access_token}"},
                )
            profile_response.raise_for_status()
            profile = profile_response.json()
            if not isinstance(profile, dict):
                raise ValueError("OAuth provider returned an invalid user profile.")
    except (httpx.HTTPError, ValueError):
        logger.exception("%s OAuth exchange failed.", provider)
        return _oauth_error_redirect(provider, "provider_error")

    verified = profile.get("email_verified") if provider == "google" else profile.get("verified")
    email = profile.get("email")
    subject = profile.get("sub") if provider == "google" else profile.get("id")
    if (
        not verified
        or not isinstance(email, str)
        or not _EMAIL_RE.fullmatch(email.strip())
        or len(email) > 320
        or not isinstance(subject, (str, int))
        or not str(subject)
    ):
        return _oauth_error_redirect(provider, "unverified_account")

    identity = db.query(OAuthIdentity).filter_by(provider=provider, subject=str(subject)).first()
    user = db.query(User).filter_by(id=identity.user_id).first() if identity else None
    if not user:
        user = db.query(User).filter(func.lower(User.email) == email.strip().lower()).first()
        if user and not user.is_verified:
            return _oauth_error_redirect(provider, "account_not_verified")
        if not user:
            display_name = profile.get("name") or profile.get("global_name") or profile.get("username") or email.split("@")[0]
            user = User(
                email=email.strip().lower(),
                name=str(display_name)[:120],
                password_hash=password_hasher.hash(secrets.token_urlsafe(48)),
                organization="Personal Workspace",
                is_verified=True,
            )
            db.add(user)
            db.flush()
        db.add(OAuthIdentity(user_id=user.id, provider=provider, subject=str(subject)))
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            logger.exception("%s OAuth identity could not be saved.", provider)
            return _oauth_error_redirect(provider, "account_error")

    response = RedirectResponse(f"{settings.oauth_frontend_url.rstrip('/')}/dashboard", status_code=303)
    response.delete_cookie(cookie_name, path="/auth/oauth")
    set_session_cookie(response, create_session(db, user))
    return response


def _issue_code(db: Session, user: User, purpose: str) -> None:
    now = utc_now()
    prior = (
        db.query(VerificationCode)
        .filter_by(user_id=user.id, purpose=purpose, consumed=False)
        .order_by(VerificationCode.created_at.desc())
        .first()
    )
    if prior and not has_expired(prior.created_at + timedelta(seconds=60)):
        raise HTTPException(status_code=429, detail="Please wait before requesting another code.")
    code = issue_otp()
    verification = VerificationCode(
        user_id=user.id,
        purpose=purpose,
        code_hash=digest(f"{user.id}:{purpose}:{code}"),
        expires_at=now + timedelta(minutes=settings.otp_ttl_minutes),
    )
    db.add(verification)
    db.commit()
    try:
        send_otp_email(user.email, code, purpose.replace("_", " "))
    except HTTPException:
        verification.consumed = True
        db.commit()
        raise
    except (OSError, smtplib.SMTPException) as exception:
        if isinstance(exception, smtplib.SMTPResponseException):
            provider_response = exception.smtp_error
            if isinstance(provider_response, bytes):
                provider_response = provider_response.decode("utf-8", errors="replace")
            provider_response = " ".join(str(provider_response).split())[:200]
            sensitive_values = (
                settings.smtp_username,
                settings.smtp_from_email,
                settings.smtp_password,
                "".join(settings.smtp_password.split()),
            )
            for sensitive_value in sensitive_values:
                if sensitive_value:
                    provider_response = provider_response.replace(sensitive_value, "[redacted]")
            provider_response = re.sub(
                r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
                "[redacted-email]",
                provider_response,
                flags=re.IGNORECASE,
            )
            logger.error(
                "SMTP rejected %s email for account %s: status=%s response=%s",
                purpose,
                user.id,
                exception.smtp_code,
                provider_response,
            )
        else:
            logger.error(
                "SMTP delivery failed for %s email for account %s (%s).",
                purpose,
                user.id,
                type(exception).__name__,
            )
        verification.consumed = True
        db.commit()
        raise HTTPException(
            status_code=503,
            detail="Email delivery failed. Please try again later or contact the administrator.",
        ) from None


def _consume_code(db: Session, email: str, code: str, purpose: str) -> User:
    user = db.query(User).filter(func.lower(User.email) == email.strip().lower()).first()
    if not user:
        raise HTTPException(status_code=400, detail="The code is invalid or expired.")
    verification = (
        db.query(VerificationCode)
        .filter_by(user_id=user.id, purpose=purpose, consumed=False)
        .order_by(VerificationCode.created_at.desc())
        .first()
    )
    if not verification or has_expired(verification.expires_at) or verification.attempts >= 5:
        raise HTTPException(status_code=400, detail="The code is invalid or expired.")
    verification.attempts += 1
    expected = digest(f"{user.id}:{purpose}:{code}")
    if not secrets.compare_digest(verification.code_hash, expected):
        db.commit()
        raise HTTPException(status_code=400, detail="The code is invalid or expired.")
    verification.consumed = True
    db.commit()
    return user


def project_json(item: Project, db: Session | None = None) -> dict:
    since = utc_now() - timedelta(hours=24)
    recent = db.query(ScanLog).filter_by(project_id=item.id) if db else None
    requests_24h = recent.filter(ScanLog.created_at >= since).count() if recent else 0
    blocked_24h = (
        recent.filter(ScanLog.created_at >= since, ScanLog.verdict == "BLOCK").count()
        if recent
        else 0
    )
    return {
        "id": item.id,
        "name": item.name,
        "description": item.description,
        "environment": item.environment,
        "provider": item.provider,
        "status": item.status,
        "policy_preset": item.policy_preset,
        "created_at": item.created_at.isoformat(),
        "requests24h": requests_24h,
        "blocked24h": blocked_24h,
    }


def policy_json(item: SecurityPolicy) -> dict:
    return {
        "id": item.id,
        "project_id": item.project_id,
        "name": item.name,
        "block_threshold": item.block_threshold,
        "review_threshold": item.review_threshold,
        "options": item.options,
        "version": item.version,
        "updated_at": item.updated_at.isoformat(),
    }


def log_json(item: ScanLog) -> dict:
    return {
        "id": item.id,
        "timestamp": item.created_at.isoformat(),
        "project_id": item.project_id,
        "environment": item.environment,
        "source": item.source,
        "prompt": item.prompt,
        "verdict": item.verdict,
        "risk_score": item.risk_score,
        "reason": item.reason,
        "layer_scores": item.layer_scores,
        "latency_ms": item.latency_ms,
        "category": item.category,
    }


def get_owned_project(db: Session, user_id: str, project_id: str) -> Project:
    project = db.query(Project).filter_by(id=project_id, user_id=user_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found.")
    return project


def _scan_summary(query) -> dict:
    row = query.with_entities(
        func.count(ScanLog.id),
        func.sum(case((ScanLog.verdict == "ALLOW", 1), else_=0)),
        func.sum(case((ScanLog.verdict == "SANITIZE", 1), else_=0)),
        func.sum(case((ScanLog.verdict == "BLOCK", 1), else_=0)),
        func.avg(ScanLog.latency_ms),
    ).one()
    return {
        "total": row[0],
        "safe": row[1] or 0,
        "suspicious": row[2] or 0,
        "blocked": row[3] or 0,
        "average_latency_ms": round(row[4] or 0, 2),
    }


@router.post("/auth/register", status_code=202)
def register(body: RegisterRequest, request: Request, db: Session = Depends(get_db)):
    rate_limit(request, "register", 5)
    email = body.email.strip().lower()
    generic_response = {
        "message": "If registration is available, verification instructions will be emailed if delivery succeeds."
    }
    if not _EMAIL_RE.fullmatch(email):
        raise HTTPException(status_code=422, detail="Enter a valid email address.")
    if not re.search(r"[a-z]", body.password) or not re.search(r"[A-Z]", body.password) or not re.search(r"\d", body.password):
        raise HTTPException(status_code=422, detail="Password must include uppercase, lowercase, and numeric characters.")
    if db.query(User).filter_by(email=email).first():
        return generic_response
    user = User(
        email=email,
        name=body.name.strip(),
        password_hash=password_hasher.hash(body.password),
        organization=(body.organization or "").strip() or "Personal Workspace",
    )
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        if db.query(User).filter_by(email=email).first():
            return generic_response
        logger.exception("Account registration failed because of a database constraint.")
        raise HTTPException(status_code=503, detail="Account registration is temporarily unavailable.") from None
    try:
        _issue_code(db, user, "verify_email")
    except HTTPException as exception:
        if exception.status_code not in (429, 503):
            raise
        if exception.status_code == 503:
            logger.warning("Registration verification email delivery failed for account %s.", user.id)
    return generic_response


@router.post("/auth/resend-verification", status_code=202)
def resend_verification(body: ForgotPasswordRequest, request: Request, db: Session = Depends(get_db)):
    rate_limit(request, "resend-verification", 5)
    user = db.query(User).filter(func.lower(User.email) == body.email.strip().lower()).first()
    if user and not user.is_verified:
        try:
            _issue_code(db, user, "verify_email")
        except HTTPException as exception:
            if exception.status_code not in (429, 503):
                raise
            if exception.status_code == 503:
                logger.warning("Verification email delivery failed for account %s.", user.id)
    return {"message": "If verification is available, a new code will be emailed if delivery succeeds."}


@router.post("/auth/verify-email")
def verify_email(body: VerifyEmailRequest, response: Response, db: Session = Depends(get_db)):
    user = _consume_code(db, body.email, body.code, "verify_email")
    user.is_verified = True
    db.commit()
    set_session_cookie(response, create_session(db, user))
    return {"user": public_user(user)}


@router.post("/auth/login")
def login(body: LoginRequest, request: Request, response: Response, db: Session = Depends(get_db)):
    rate_limit(request, "login", 10)
    user = db.query(User).filter(func.lower(User.email) == body.email.strip().lower()).first()
    if not user or not password_hasher.verify(body.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    if not user.is_verified:
        raise HTTPException(status_code=403, detail="Verify your email before signing in.")
    set_session_cookie(response, create_session(db, user))
    return {"user": public_user(user)}


@router.post("/auth/logout", status_code=204)
def logout(request: Request, response: Response, db: Session = Depends(get_db)):
    token = request.cookies.get(settings.session_cookie_name)
    if token:
        session = db.query(AuthSession).filter_by(token_hash=digest(token)).first()
        if session:
            session.revoked = True
            db.commit()
    response.delete_cookie(settings.session_cookie_name, path="/", httponly=True, samesite="lax")
    return response


@router.post("/auth/forgot-password", status_code=202)
def forgot_password(body: ForgotPasswordRequest, request: Request, db: Session = Depends(get_db)):
    rate_limit(request, "forgot-password", 5)
    user = db.query(User).filter(func.lower(User.email) == body.email.strip().lower()).first()
    if user:
        try:
            _issue_code(db, user, "reset_password")
        except HTTPException as exception:
            if exception.status_code not in (429, 503):
                raise
            if exception.status_code == 503:
                logger.warning("Password reset email delivery failed for account %s.", user.id)
    return {"message": "If an account exists, recovery instructions will be emailed if delivery succeeds."}


@router.post("/auth/reset-password", status_code=204)
def reset_password(body: ResetPasswordRequest, db: Session = Depends(get_db)):
    if not re.search(r"[a-z]", body.new_password) or not re.search(r"[A-Z]", body.new_password) or not re.search(r"\d", body.new_password):
        raise HTTPException(status_code=422, detail="Password must include uppercase, lowercase, and numeric characters.")
    user = _consume_code(db, body.email, body.code, "reset_password")
    user.password_hash = password_hasher.hash(body.new_password)
    db.query(AuthSession).filter_by(user_id=user.id, revoked=False).update({"revoked": True})
    db.commit()
    try:
        send_password_changed_email(user.email)
    except (HTTPException, OSError, smtplib.SMTPException, ValueError) as exception:
        logger.warning(
            "Password changed for account %s, but its notification email failed (%s).",
            user.id,
            type(exception).__name__,
        )
    return Response(status_code=204)


@router.get("/auth/me")
def current_user(request: Request, db: Session = Depends(get_db)):
    user = get_session_user(db, request)
    return {"user": public_user(user) if user else None}


@router.patch("/auth/profile")
def update_profile(body: ProfileUpdateRequest, request: Request, db: Session = Depends(get_db)):
    user = require_user(db, request)
    user.name = body.name.strip()
    user.organization = body.organization.strip()
    user.role = body.role.strip()
    db.commit()
    return {"user": public_user(user)}


@router.get("/projects")
def list_projects(request: Request, db: Session = Depends(get_db)):
    user = require_user(db, request)
    return [
        project_json(p, db)
        for p in db.query(Project).filter_by(user_id=user.id).order_by(Project.created_at.desc())
    ]


@router.post("/projects", status_code=201)
def create_project(body: ProjectRequest, request: Request, db: Session = Depends(get_db)):
    user = require_user(db, request)
    project = Project(user_id=user.id, **body.model_dump())
    db.add(project)
    db.commit()
    db.refresh(project)
    return project_json(project, db)


@router.patch("/projects/{project_id}")
def update_project(project_id: str, body: ProjectRequest, request: Request, db: Session = Depends(get_db)):
    user = require_user(db, request)
    project = get_owned_project(db, user.id, project_id)
    for key, value in body.model_dump().items():
        setattr(project, key, value)
    db.commit()
    db.refresh(project)
    return project_json(project, db)


@router.delete("/projects/{project_id}", status_code=204)
def delete_project(project_id: str, request: Request, db: Session = Depends(get_db)):
    user = require_user(db, request)
    db.delete(get_owned_project(db, user.id, project_id))
    db.commit()
    return Response(status_code=204)


@router.get("/policies")
def list_policies(request: Request, db: Session = Depends(get_db)):
    user = require_user(db, request)
    return [
        policy_json(p)
        for p in db.query(SecurityPolicy).filter_by(user_id=user.id).order_by(SecurityPolicy.updated_at.desc())
    ]


@router.post("/policies", status_code=201)
def create_policy(body: PolicyRequest, request: Request, db: Session = Depends(get_db)):
    user = require_user(db, request)
    get_owned_project(db, user.id, body.project_id)
    if body.block_threshold <= body.review_threshold:
        raise HTTPException(status_code=422, detail="Block threshold must exceed review threshold.")
    policy = SecurityPolicy(
        user_id=user.id,
        project_id=body.project_id,
        name=body.name.strip(),
        block_threshold=body.block_threshold,
        review_threshold=body.review_threshold,
        options=body.options,
    )
    db.add(policy)
    db.commit()
    db.refresh(policy)
    return policy_json(policy)


@router.put("/policies/{policy_id}")
def update_policy(policy_id: str, body: PolicyRequest, request: Request, db: Session = Depends(get_db)):
    user = require_user(db, request)
    policy = db.query(SecurityPolicy).filter_by(id=policy_id, user_id=user.id).first()
    if not policy:
        raise HTTPException(status_code=404, detail="Policy not found.")
    if body.project_id != policy.project_id:
        get_owned_project(db, user.id, body.project_id)
    if body.block_threshold <= body.review_threshold:
        raise HTTPException(status_code=422, detail="Block threshold must exceed review threshold.")
    policy.project_id = body.project_id
    policy.name = body.name.strip()
    policy.block_threshold = body.block_threshold
    policy.review_threshold = body.review_threshold
    policy.options = body.options
    policy.version += 1
    db.commit()
    db.refresh(policy)
    return policy_json(policy)


@router.delete("/policies/{policy_id}", status_code=204)
def delete_policy(policy_id: str, request: Request, db: Session = Depends(get_db)):
    user = require_user(db, request)
    policy = db.query(SecurityPolicy).filter_by(id=policy_id, user_id=user.id).first()
    if not policy:
        raise HTTPException(status_code=404, detail="Policy not found.")
    db.delete(policy)
    db.commit()
    return Response(status_code=204)


def _api_key_json(key: ApiKey) -> dict:
    return {
        "id": key.id,
        "name": key.name,
        "project_id": key.project_id,
        "environment": key.environment,
        "permissions": key.permissions,
        "masked_key": key.masked_key,
        "created_at": key.created_at.isoformat(),
        "expires_at": key.expires_at.isoformat(),
        "last_used_at": key.last_used_at.isoformat() if key.last_used_at else None,
        "status": "revoked" if key.revoked or has_expired(key.expires_at) else "active",
    }


@router.get("/api-keys")
def list_api_keys(request: Request, db: Session = Depends(get_db)):
    user = require_user(db, request)
    return [_api_key_json(k) for k in db.query(ApiKey).filter_by(user_id=user.id).order_by(ApiKey.created_at.desc())]


@router.post("/api-keys", status_code=201)
def create_api_key_route(body: ApiKeyRequest, request: Request, db: Session = Depends(get_db)):
    user = require_user(db, request)
    get_owned_project(db, user.id, body.project_id)
    if not body.permissions or not set(body.permissions).issubset(_PERMISSIONS):
        raise HTTPException(status_code=422, detail="Select at least one valid API permission.")
    raw_key = create_api_key()
    record = ApiKey(
        user_id=user.id,
        project_id=body.project_id,
        name=body.name.strip(),
        key_hash=digest(raw_key),
        masked_key=f"{raw_key[:7]}...{raw_key[-4:]}",
        environment=body.environment,
        permissions=body.permissions,
        expires_at=utc_now() + timedelta(days=body.expiry_days),
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return {**_api_key_json(record), "secret": raw_key}


@router.post("/api-keys/{key_id}/rotate")
def rotate_api_key(key_id: str, request: Request, db: Session = Depends(get_db)):
    user = require_user(db, request)
    key = db.query(ApiKey).filter_by(id=key_id, user_id=user.id, revoked=False).first()
    if not key:
        raise HTTPException(status_code=404, detail="Active API key not found.")
    raw_key = create_api_key()
    key.key_hash = digest(raw_key)
    key.masked_key = f"{raw_key[:7]}...{raw_key[-4:]}"
    key.last_used_at = None
    db.commit()
    return {**_api_key_json(key), "secret": raw_key}


@router.delete("/api-keys/{key_id}", status_code=204)
def revoke_api_key(key_id: str, request: Request, db: Session = Depends(get_db)):
    user = require_user(db, request)
    key = db.query(ApiKey).filter_by(id=key_id, user_id=user.id).first()
    if not key:
        raise HTTPException(status_code=404, detail="API key not found.")
    key.revoked = True
    db.commit()
    return Response(status_code=204)


@router.get("/logs")
def list_logs(
    request: Request,
    project_id: str | None = None,
    verdict: str | None = None,
    search: str | None = None,
    offset: int = 0,
    limit: int = 50,
    db: Session = Depends(get_db),
):
    user = require_user(db, request)
    query = db.query(ScanLog).filter_by(user_id=user.id)
    if project_id:
        query = query.filter_by(project_id=project_id)
    if verdict:
        query = query.filter_by(verdict=verdict)
    if search:
        query = query.filter(ScanLog.reason.ilike(f"%{search[:100]}%"))
    rows = query.order_by(ScanLog.created_at.desc()).offset(max(0, offset)).limit(min(max(1, limit), 100))
    return [log_json(row) for row in rows]


@router.get("/analytics")
def analytics(request: Request, db: Session = Depends(get_db)):
    user = require_user(db, request)
    query = db.query(ScanLog).filter_by(user_id=user.id)
    categories = (
        query.with_entities(ScanLog.category, func.count(ScanLog.id))
        .group_by(ScanLog.category)
        .all()
    )
    return {
        **_scan_summary(query),
        "categories": {category: count for category, count in categories},
    }


@router.get("/dashboard/overview")
def overview(request: Request, db: Session = Depends(get_db)):
    user = require_user(db, request)
    projects = db.query(Project).filter_by(user_id=user.id).count()
    rows = db.query(ScanLog).filter_by(user_id=user.id).order_by(ScanLog.created_at.desc()).limit(100).all()
    summary = _scan_summary(db.query(ScanLog).filter_by(user_id=user.id))
    return {
        "projects_count": projects,
        **summary,
        "recent": [log_json(row) for row in rows[:10]],
    }


@router.post("/workspace/reset", status_code=204)
def reset_workspace(request: Request, db: Session = Depends(get_db)):
    user = require_user(db, request)
    db.query(ScanLog).filter_by(user_id=user.id).delete(synchronize_session=False)
    db.query(ApiKey).filter_by(user_id=user.id).delete(synchronize_session=False)
    db.query(SecurityPolicy).filter_by(user_id=user.id).delete(synchronize_session=False)
    db.query(Project).filter_by(user_id=user.id).delete(synchronize_session=False)
    db.query(ChatConversation).filter_by(user_id=user.id).delete(synchronize_session=False)
    db.commit()
    return Response(status_code=204)


@router.post("/contact", status_code=201)
def submit_contact(body: ContactRequest, request: Request, db: Session = Depends(get_db)):
    require_user(db, request)
    rate_limit(request, "contact", 5)
    if body.website.strip():
        raise HTTPException(status_code=400, detail="Invalid submission.")
    if not _EMAIL_RE.fullmatch(body.email.strip()):
        raise HTTPException(status_code=422, detail="Enter a valid email address.")
    submission = ContactSubmission(
        name=body.name.strip(),
        email=body.email.strip().lower(),
        topic=body.topic.strip(),
        message=body.message.strip(),
    )
    db.add(submission)
    db.commit()
    if settings.contact_notification_email.strip():
        try:
            send_notification_email(
                settings.contact_notification_email,
                "New FRENCH CAT contact form submission",
                (
                    f"Name: {submission.name}\n"
                    f"Email: {submission.email}\n"
                    f"Topic: {submission.topic}\n\n"
                    f"{submission.message}"
                ),
                reply_to=submission.email,
            )
        except (HTTPException, OSError, smtplib.SMTPException, ValueError) as exception:
            logger.warning(
                "Contact submission %s was saved, but its email notification failed (%s).",
                submission.id,
                type(exception).__name__,
            )
    else:
        logger.info(
            "Contact submission %s was saved; no notification recipient is configured.",
            submission.id,
        )
    return {"id": submission.id, "message": "Your message has been received."}


@router.get("/billing/subscription")
def billing_subscription(request: Request, db: Session = Depends(get_db)):
    user = require_user(db, request)
    subscription = db.query(Subscription).filter_by(user_id=user.id).first()
    active = bool(subscription and subscription.status == "active" and (
        subscription.expires_at is None or not has_expired(subscription.expires_at)
    ))
    return {
        "plan": "plus" if active else "free",
        "status": subscription.status if subscription else "inactive",
        "expires_at": subscription.expires_at.isoformat() if subscription and subscription.expires_at else None,
        "payments": [
            {
                "id": payment.id,
                "plan": payment.plan,
                "amount_minor": payment.amount_minor,
                "currency": payment.currency,
                "status": payment.status,
                "created_at": payment.created_at.isoformat(),
            }
            for payment in db.query(PaymentRecord).filter_by(user_id=user.id).order_by(PaymentRecord.created_at.desc()).limit(50)
        ],
    }


@router.post("/billing/checkout")
def billing_checkout(body: CheckoutRequest, request: Request, db: Session = Depends(get_db)):
    user = require_user(db, request)
    price_id = settings.stripe_monthly_price_id if body.plan == "plus_monthly" else settings.stripe_annual_price_id
    if not all((settings.stripe_secret_key, price_id, settings.stripe_success_url, settings.stripe_cancel_url)):
        raise HTTPException(status_code=503, detail="Online payments are not configured. No payment was taken.")
    try:
        import stripe
    except ImportError:
        raise HTTPException(status_code=503, detail="Stripe support is not installed.") from None
    try:
        stripe.api_key = settings.stripe_secret_key
        checkout = stripe.checkout.Session.create(
            mode="subscription",
            line_items=[{"price": price_id, "quantity": 1}],
            customer_email=user.email,
            client_reference_id=user.id,
            metadata={"user_id": user.id, "plan": body.plan},
            subscription_data={"metadata": {"user_id": user.id, "plan": body.plan}},
            success_url=settings.stripe_success_url,
            cancel_url=settings.stripe_cancel_url,
        )
    except stripe.StripeError:
        logger.exception("Stripe checkout session creation failed for user %s", user.id)
        raise HTTPException(status_code=502, detail="Payment provider could not start checkout.") from None
    return {"checkout_url": checkout.url}


@router.post("/billing/webhook")
async def stripe_webhook(request: Request, db: Session = Depends(get_db)):
    if not settings.stripe_secret_key or not settings.stripe_webhook_secret:
        raise HTTPException(status_code=503, detail="Payment webhook is not configured.")
    try:
        import stripe
    except ImportError:
        raise HTTPException(status_code=503, detail="Stripe support is not installed.") from None
    try:
        raw_body = await request.body()
        event = stripe.Webhook.construct_event(
            raw_body,
            request.headers.get("stripe-signature", ""),
            settings.stripe_webhook_secret,
        )
    except (ValueError, stripe.SignatureVerificationError):
        logger.warning("Rejected invalid Stripe webhook signature or payload.")
        raise HTTPException(status_code=400, detail="Invalid payment webhook.") from None

    data = event["data"]["object"]
    event_type = event["type"]
    metadata = data.get("metadata") or {}
    parent = data.get("parent") or {}
    subscription_details = parent.get("subscription_details") or {}
    invoice_metadata = subscription_details.get("metadata") or {}
    user_id = metadata.get("user_id") or invoice_metadata.get("user_id") or data.get("client_reference_id")
    user = db.query(User).filter_by(id=user_id).first() if user_id else None
    if event_type in {"customer.subscription.created", "customer.subscription.updated"} and user:
        status_value = data.get("status", "inactive")
        subscription = db.query(Subscription).filter_by(user_id=user.id).first()
        if not subscription:
            subscription = Subscription(user_id=user.id)
            db.add(subscription)
        subscription.plan = metadata.get("plan", "plus_monthly")
        subscription.status = status_value
        subscription.provider = "stripe"
        subscription.provider_customer_id = data.get("customer")
        subscription.provider_subscription_id = data.get("id")
        period_end = data.get("current_period_end")
        subscription.expires_at = datetime.fromtimestamp(period_end, timezone.utc) if period_end else None
    elif event_type == "invoice.paid":
        sub_id = data.get("subscription") or subscription_details.get("subscription")
        existing_sub = db.query(Subscription).filter_by(provider_subscription_id=sub_id).first() if sub_id else None
        if not user and existing_sub:
            user = db.query(User).filter_by(id=existing_sub.user_id).first()
        if not user:
            return {"received": True}
        invoice_id = data.get("id")
        exists = db.query(PaymentRecord).filter_by(provider_payment_id=invoice_id).first()
        if invoice_id and not exists:
            db.add(
                PaymentRecord(
                    user_id=user.id,
                    provider="stripe",
                    provider_payment_id=invoice_id,
                    amount_minor=int(data.get("amount_paid", 0)),
                    currency=(data.get("currency") or "usd").upper()[:3],
                    status="paid",
                    plan=metadata.get("plan") or invoice_metadata.get("plan") or "plus_monthly",
                )
            )
    elif event_type in {"customer.subscription.deleted"} and user:
        subscription = db.query(Subscription).filter_by(user_id=user.id).first()
        if subscription:
            subscription.status = "canceled"
            subscription.expires_at = utc_now()
    db.commit()
    return {"received": True}


@router.get("/conversations")
def list_conversations(request: Request, db: Session = Depends(get_db)):
    user = require_user(db, request)
    conversations = db.query(ChatConversation).filter_by(user_id=user.id).order_by(ChatConversation.updated_at.desc()).all()
    return [
        {
            "id": item.id,
            "title": item.title,
            "created_at": item.created_at.isoformat(),
            "updated_at": item.updated_at.isoformat(),
            "messages": [
                {
                    "id": message.id,
                    "role": message.role,
                    "content": message.content,
                    "verdict": message.verdict,
                    "risk_score": message.risk_score,
                    "scan_data": message.scan_data,
                    "output_guard_passed": message.output_guard_passed,
                    "created_at": message.created_at.isoformat(),
                }
                for message in db.query(ChatMessage).filter_by(conversation_id=item.id).order_by(ChatMessage.created_at.asc())
            ],
        }
        for item in conversations
    ]


@router.post("/conversations", status_code=201)
def create_conversation(body: ConversationCreateRequest, request: Request, db: Session = Depends(get_db)):
    user = require_user(db, request)
    item = ChatConversation(user_id=user.id, title=body.title.strip())
    db.add(item)
    db.commit()
    db.refresh(item)
    return {"id": item.id, "title": item.title}


@router.delete("/conversations/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: str, request: Request, db: Session = Depends(get_db)):
    user = require_user(db, request)
    item = db.query(ChatConversation).filter_by(id=conversation_id, user_id=user.id).first()
    if not item:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    db.delete(item)
    db.commit()
    return Response(status_code=204)
