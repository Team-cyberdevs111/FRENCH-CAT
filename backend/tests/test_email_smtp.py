from dataclasses import replace
import smtplib
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

from fastapi import HTTPException
import pytest

from app import security, workspace_api
from app.config import settings


@pytest.mark.parametrize("password", ["xsmtpsib-dummy", "xkeysib-dummy"])
def test_gmail_rejects_brevo_credentials_before_connecting(monkeypatch, password):
    gmail_settings = replace(
        settings,
        smtp_host="smtp.gmail.com",
        smtp_port=587,
        smtp_username="owner@gmail.com",
        smtp_password=password,
        smtp_from_email="owner@gmail.com",
        smtp_use_tls=True,
    )
    smtp_factory = Mock()
    monkeypatch.setattr(security, "settings", gmail_settings)
    monkeypatch.setattr(security.smtplib, "SMTP", smtp_factory)

    with pytest.raises(HTTPException) as error:
        security.send_otp_email("recipient@example.com", "123456", "verify email")

    assert error.value.status_code == 503
    assert "Google App Password" in error.value.detail
    smtp_factory.assert_not_called()


def test_gmail_uses_starttls_and_normalizes_app_password_spaces(monkeypatch):
    gmail_settings = replace(
        settings,
        smtp_host="smtp.gmail.com",
        smtp_port=587,
        smtp_username="owner@gmail.com",
        smtp_password="abcd efgh ijkl mnop",
        smtp_from_email="owner@gmail.com",
        smtp_use_tls=True,
    )
    smtp_client = MagicMock()
    smtp_client.send_message.return_value = {}
    smtp_context = MagicMock()
    smtp_context.__enter__.return_value = smtp_client
    smtp_factory = Mock(return_value=smtp_context)
    monkeypatch.setattr(security, "settings", gmail_settings)
    monkeypatch.setattr(security.smtplib, "SMTP", smtp_factory)

    security.send_otp_email("recipient@example.com", "123456", "verify email")

    smtp_factory.assert_called_once_with("smtp.gmail.com", 587, timeout=10)
    smtp_client.starttls.assert_called_once_with()
    smtp_client.login.assert_called_once_with("owner@gmail.com", "abcdefghijklmnop")
    smtp_client.send_message.assert_called_once()


def test_gmail_rejects_sender_that_does_not_match_authenticated_account(monkeypatch):
    gmail_settings = replace(
        settings,
        smtp_host="smtp.gmail.com",
        smtp_port=587,
        smtp_username="owner@gmail.com",
        smtp_password="abcdefghijklmnop",
        smtp_from_email="different@gmail.com",
        smtp_use_tls=True,
    )
    smtp_factory = Mock()
    monkeypatch.setattr(security, "settings", gmail_settings)
    monkeypatch.setattr(security.smtplib, "SMTP", smtp_factory)

    with pytest.raises(HTTPException) as error:
        security.send_otp_email("recipient@example.com", "123456", "verify email")

    assert error.value.status_code == 503
    assert "sender must match" in error.value.detail
    smtp_factory.assert_not_called()


def test_smtp_requires_authentication_and_starttls(monkeypatch):
    incomplete_settings = replace(
        settings,
        smtp_host="smtp.example.test",
        smtp_port=587,
        smtp_username="",
        smtp_password="",
        smtp_from_email="sender@example.test",
        smtp_use_tls=True,
    )
    smtp_factory = Mock()
    monkeypatch.setattr(security, "settings", incomplete_settings)
    monkeypatch.setattr(security.smtplib, "SMTP", smtp_factory)

    with pytest.raises(HTTPException) as error:
        security.send_otp_email("recipient@example.test", "123456", "verify email")

    assert error.value.status_code == 503
    assert "username, and password" in error.value.detail
    smtp_factory.assert_not_called()


def test_smtp_rejects_disabled_starttls(monkeypatch):
    insecure_settings = replace(
        settings,
        smtp_host="smtp.example.test",
        smtp_port=587,
        smtp_username="sender@example.test",
        smtp_password="test-password",
        smtp_from_email="sender@example.test",
        smtp_use_tls=False,
    )
    smtp_factory = Mock()
    monkeypatch.setattr(security, "settings", insecure_settings)
    monkeypatch.setattr(security.smtplib, "SMTP", smtp_factory)

    with pytest.raises(HTTPException) as error:
        security.send_otp_email("recipient@example.test", "123456", "verify email")

    assert error.value.status_code == 503
    assert "STARTTLS" in error.value.detail
    smtp_factory.assert_not_called()


def test_notification_email_supports_a_validated_reply_to(monkeypatch):
    gmail_settings = replace(
        settings,
        smtp_host="smtp.gmail.com",
        smtp_port=587,
        smtp_username="owner@gmail.com",
        smtp_password="abcdefghijklmnop",
        smtp_from_email="owner@gmail.com",
        smtp_use_tls=True,
    )
    smtp_client = MagicMock()
    smtp_client.send_message.return_value = {}
    smtp_context = MagicMock()
    smtp_context.__enter__.return_value = smtp_client
    monkeypatch.setattr(security, "settings", gmail_settings)
    monkeypatch.setattr(security.smtplib, "SMTP", Mock(return_value=smtp_context))

    security.send_notification_email(
        "support@example.test",
        "Contact request",
        "A visitor sent a message.",
        reply_to="visitor@example.test",
    )

    sent_message = smtp_client.send_message.call_args.args[0]
    assert sent_message["Reply-To"] == "visitor@example.test"
    assert sent_message["To"] == "support@example.test"
    smtp_client.starttls.assert_called_once_with()
    smtp_client.login.assert_called_once_with("owner@gmail.com", "abcdefghijklmnop")


def test_failed_otp_delivery_consumes_the_unsent_code(monkeypatch):
    db = Mock()
    db.query.return_value.filter_by.return_value.order_by.return_value.first.return_value = None
    user = SimpleNamespace(id="user-1", email="owner@gmail.com")
    monkeypatch.setattr(
        workspace_api,
        "send_otp_email",
        Mock(side_effect=HTTPException(status_code=503, detail="delivery blocked")),
    )

    with pytest.raises(HTTPException):
        workspace_api._issue_code(db, user, "verify_email")

    unsent_code = db.add.call_args.args[0]
    assert unsent_code.consumed is True
    assert db.commit.call_count == 2


def test_smtp_error_log_redacts_credentials_and_email(monkeypatch):
    smtp_settings = replace(
        settings,
        smtp_username="owner@example.test",
        smtp_password="secret-value",
        smtp_from_email="owner@example.test",
    )
    db = Mock()
    db.query.return_value.filter_by.return_value.order_by.return_value.first.return_value = None
    user = SimpleNamespace(id="user-1", email="owner@example.test")
    error_logger = Mock()
    monkeypatch.setattr(workspace_api, "settings", smtp_settings)
    monkeypatch.setattr(workspace_api.logger, "error", error_logger)
    monkeypatch.setattr(
        workspace_api,
        "send_otp_email",
        Mock(
            side_effect=smtplib.SMTPAuthenticationError(
                535, b"secret-value owner@example.test rejected"
            )
        ),
    )

    with pytest.raises(HTTPException) as error:
        workspace_api._issue_code(db, user, "verify_email")

    assert error.value.status_code == 503
    error_logger.assert_called_once()
    log_message = " ".join(str(value) for value in error_logger.call_args.args)
    assert "535" in log_message
    assert "secret-value" not in log_message
    assert "owner@example.test" not in log_message


def test_password_reset_sends_change_notification_after_commit(monkeypatch):
    user = SimpleNamespace(id="user-1", email="owner@example.test", password_hash="old-hash")
    database = Mock()
    events = []
    database.commit.side_effect = lambda: events.append("commit")
    notification = Mock(side_effect=lambda email: events.append(f"notification:{email}"))
    monkeypatch.setattr(workspace_api, "_consume_code", Mock(return_value=user))
    monkeypatch.setattr(
        workspace_api,
        "password_hasher",
        SimpleNamespace(hash=Mock(return_value="new-hash")),
    )
    monkeypatch.setattr(workspace_api, "send_password_changed_email", notification)

    response = workspace_api.reset_password(
        SimpleNamespace(
            email=user.email,
            code="123456",
            new_password="StrongPassword123",
        ),
        database,
    )

    assert response.status_code == 204
    assert user.password_hash == "new-hash"
    assert events == ["commit", "notification:owner@example.test"]


def test_contact_form_sends_configured_notification(monkeypatch):
    monkeypatch.setattr(workspace_api, "require_user", Mock())
    database = Mock()
    database.add.side_effect = lambda submission: setattr(submission, "id", "contact-1")
    notification = Mock()
    monkeypatch.setattr(workspace_api, "rate_limit", Mock())
    monkeypatch.setattr(
        workspace_api,
        "settings",
        replace(settings, contact_notification_email="support@example.test"),
    )
    monkeypatch.setattr(workspace_api, "send_notification_email", notification)

    response = workspace_api.submit_contact(
        SimpleNamespace(
            name="Visitor",
            email="visitor@example.test",
            topic="Support",
            message="Please help with the service.",
            website="",
        ),
        Mock(),
        database,
    )

    assert response == {"id": "contact-1", "message": "Your message has been received."}
    notification.assert_called_once()
    assert notification.call_args.args[0] == "support@example.test"
    assert notification.call_args.kwargs["reply_to"] == "visitor@example.test"


@pytest.mark.parametrize("route_name", ["resend_verification", "forgot_password"])
@pytest.mark.parametrize("failure_status", [429, 503])
def test_recovery_email_failure_does_not_reveal_account_existence(monkeypatch, route_name, failure_status):
    monkeypatch.setattr(workspace_api, "rate_limit", Mock())
    monkeypatch.setattr(
        workspace_api,
        "_issue_code",
        Mock(side_effect=HTTPException(status_code=failure_status, detail="delivery blocked")),
    )
    existing_user = SimpleNamespace(id="user-1", is_verified=False)
    existing_db = Mock()
    existing_db.query.return_value.filter.return_value.first.return_value = existing_user
    missing_db = Mock()
    missing_db.query.return_value.filter.return_value.first.return_value = None
    body = SimpleNamespace(email="owner@example.com")

    if route_name == "resend_verification":
        existing_response = workspace_api.resend_verification(body, Mock(), existing_db)
        missing_response = workspace_api.resend_verification(body, Mock(), missing_db)
    else:
        existing_response = workspace_api.forgot_password(body, Mock(), existing_db)
        missing_response = workspace_api.forgot_password(body, Mock(), missing_db)

    assert existing_response == missing_response
    assert "if delivery succeeds" in existing_response["message"]
