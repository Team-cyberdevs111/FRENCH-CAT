"""Authentication primitives shared by the API endpoints."""

import hashlib
import hmac
import re
import secrets
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
import smtplib

import httpx
from fastapi import HTTPException, Request, status
from pwdlib import PasswordHash
from sqlalchemy.orm import Session

from app.config import settings
from app.models import ApiKey, AuthSession, User

password_hasher = PasswordHash.recommended()
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def has_expired(value: datetime) -> bool:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value <= utc_now()


def digest(value: str) -> str:
    return hmac.new(settings.session_secret.encode(), value.encode(), hashlib.sha256).hexdigest()


def public_user(user: User) -> dict:
    return {
        "id": user.id,
        "name": user.name,
        "email": user.email,
        "organization": user.organization,
        "role": user.role,
        "createdAt": user.created_at.isoformat(),
    }


def create_session(db: Session, user: User) -> str:
    raw_token = secrets.token_urlsafe(48)
    db.add(
        AuthSession(
            user_id=user.id,
            token_hash=digest(raw_token),
            expires_at=utc_now() + timedelta(hours=settings.session_ttl_hours),
        )
    )
    db.commit()
    return raw_token


def get_session_user(db: Session, request: Request) -> User | None:
    raw_token = request.cookies.get(settings.session_cookie_name)
    if not raw_token:
        return None
    session = (
        db.query(AuthSession)
        .filter_by(token_hash=digest(raw_token), revoked=False)
        .first()
    )
    if not session or has_expired(session.expires_at):
        return None
    return db.query(User).filter_by(id=session.user_id, is_verified=True).first()


def require_user(db: Session, request: Request) -> User:
    user = get_session_user(db, request)
    if not user:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required.")
    return user


def create_api_key() -> str:
    return f"fc_{secrets.token_urlsafe(36)}"


def authenticate_api_key(db: Session, raw_key: str, permission: str) -> ApiKey:
    key = db.query(ApiKey).filter_by(key_hash=digest(raw_key), revoked=False).first()
    if not key or has_expired(key.expires_at):
        raise HTTPException(status_code=401, detail="Invalid or expired API key.")
    if permission not in key.permissions and "admin" not in key.permissions:
        raise HTTPException(status_code=403, detail="API key does not grant this permission.")
    key.last_used_at = utc_now()
    db.commit()
    return key


def issue_otp() -> str:
    return f"{secrets.randbelow(900_000) + 100_000:06d}"


def _smtp_configuration() -> tuple[str, int, str, str, str]:
    smtp_values = (
        settings.smtp_host.strip(),
        settings.smtp_from_email.strip(),
        settings.smtp_username.strip(),
        settings.smtp_password.strip(),
    )
    if not all(smtp_values):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="SMTP host, sender, username, and password must all be configured.",
        )
    if not settings.smtp_use_tls:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="SMTP STARTTLS must be enabled.",
        )

    smtp_host = settings.smtp_host.strip()
    smtp_username = settings.smtp_username.strip()
    smtp_password = settings.smtp_password
    if smtp_host.lower() == "smtp.gmail.com":
        smtp_password = "".join(smtp_password.split())
        if smtp_password.lower().startswith(("xsmtpsib-", "xkeysib-")):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Gmail SMTP requires a Google App Password. Update the server-side SMTP_PASSWORD.",
            )
        if not smtp_password:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Gmail SMTP authentication and STARTTLS must be configured.",
            )
        if settings.smtp_port != 587:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Gmail SMTP must use port 587 with STARTTLS.",
            )
        if smtp_username.lower() != settings.smtp_from_email.strip().lower():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="The Gmail SMTP sender must match the authenticated Gmail account.",
            )
    if not _EMAIL_RE.fullmatch(settings.smtp_from_email.strip()):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The SMTP sender address is invalid.",
        )
    return (
        smtp_host,
        settings.smtp_port,
        smtp_username,
        smtp_password,
        settings.smtp_from_email.strip(),
    )


def send_notification_email(
    email: str,
    subject: str,
    text: str,
    reply_to: str | None = None,
) -> None:
    if not _EMAIL_RE.fullmatch(email.strip()):
        raise HTTPException(status_code=422, detail="A valid email recipient is required.")
    if reply_to is not None and not _EMAIL_RE.fullmatch(reply_to.strip()):
        raise HTTPException(status_code=422, detail="A valid reply-to address is required.")
    if "\r" in subject or "\n" in subject:
        raise HTTPException(status_code=422, detail="Invalid email subject.")

    if settings.email_provider == "brevo":
        if not settings.brevo_api_key or not _EMAIL_RE.fullmatch(settings.smtp_from_email):
            raise HTTPException(status_code=503, detail="Email delivery is not configured.")
        payload = {
            "sender": {"email": settings.smtp_from_email, "name": "FRENCH CAT"},
            "to": [{"email": email.strip()}],
            "subject": subject,
            "textContent": text,
        }
        if reply_to:
            payload["replyTo"] = {"email": reply_to.strip()}
        try:
            response = httpx.post(
                "https://api.brevo.com/v3/smtp/email",
                headers={"api-key": settings.brevo_api_key},
                json=payload,
                timeout=12,
            )
            response.raise_for_status()
        except httpx.HTTPError:
            raise HTTPException(status_code=503, detail="Email delivery is temporarily unavailable.") from None
        return

    smtp_host, smtp_port, smtp_username, smtp_password, from_email = _smtp_configuration()
    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = from_email
    message["To"] = email.strip()
    if reply_to is not None:
        message["Reply-To"] = reply_to.strip()
    message.set_content(text)
    with smtplib.SMTP(smtp_host, smtp_port, timeout=10) as server:
        server.starttls()
        server.login(smtp_username, smtp_password)
        refused = server.send_message(message)
        if refused:
            raise smtplib.SMTPRecipientsRefused(refused)


def send_otp_email(email: str, code: str, purpose: str) -> None:
    smtp_values = (
        settings.smtp_host.strip(),
        settings.smtp_from_email.strip(),
        settings.smtp_username.strip(),
        settings.smtp_password.strip(),
    )
    if settings.email_provider == "smtp" and not any(smtp_values):
        if settings.environment.lower() != "development":
            raise HTTPException(
                status_code=503,
                detail="Email verification is not configured. Contact the administrator.",
            )
        import logging

        logging.getLogger(__name__).warning(
            "Development-only %s verification code for %s: %s", purpose, email, code
        )
        return
    send_notification_email(
        email,
        "FRENCH CAT verification code",
        f"Your FRENCH CAT {purpose} code is {code}. "
        f"It expires in {settings.otp_ttl_minutes} minutes.",
    )


def send_password_changed_email(email: str) -> None:
    send_notification_email(
        email,
        "FRENCH CAT password changed",
        "Your FRENCH CAT account password was changed. "
        "If you did not make this change, reset your password and contact support.",
    )
