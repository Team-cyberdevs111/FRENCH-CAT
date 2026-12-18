from dataclasses import replace
from unittest.mock import Mock

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app import security, inference_service
from app.config import settings
from app.inference_client import RemotePipeline


def test_private_inference_boundary(monkeypatch):
    secret = "example-test-secret-" * 3
    config = replace(settings, inference_url="https://example.test", inference_secret=secret)
    monkeypatch.setattr(inference_service, "settings", config)
    pipeline = Mock()
    monkeypatch.setattr(inference_service.app.state, "pipeline", pipeline, raising=False)
    client = TestClient(inference_service.app)
    assert client.post("/scan", json={"prompt": "Test"}).status_code == 401
    pipeline.scan.assert_not_called()
    from app.schemas import ScanResponse
    pipeline.scan.return_value = ScanResponse(
        verdict="ALLOW", risk_score=0, layer_scores={"classifier": 0},
        layer_triggered="none", reason="OK", normalized_prompt="Test",
        latency_ms={}, classifier_backend="transformer",
    )
    def forward(url, headers, json, timeout):
        response = client.post("/scan", headers=headers, json=json)
        return httpx.Response(
            response.status_code, content=response.content, request=httpx.Request("POST", url)
        )
    monkeypatch.setattr(httpx, "post", forward)
    remote = RemotePipeline(config)
    assert remote.scan("Test", {"blockThreshold": 65}).verdict == "ALLOW"
    pipeline.scan.assert_called_once_with("Test", policy={"blockThreshold": 65})
    pipeline.scan.return_value.classifier_backend = None
    with pytest.raises(HTTPException) as exc:
        remote.scan("Test")
    assert exc.value.status_code == 503


def test_inference_timeout_fails_closed(monkeypatch):
    monkeypatch.setattr(httpx, "post", Mock(side_effect=httpx.ReadTimeout("cold start")))
    with pytest.raises(HTTPException) as exc:
        RemotePipeline(settings).scan("Test")
    assert exc.value.status_code == 503


def test_brevo_delivery(monkeypatch):
    monkeypatch.setattr(security, "settings", replace(
        settings, email_provider="brevo", smtp_from_email="sender@example.org",
        brevo_api_key="test", smtp_host="", smtp_password="", smtp_username="",
    ))
    sender = Mock()
    monkeypatch.setattr(httpx, "post", sender)
    security.send_otp_email("test@example.org", "123456", "verification")
    assert "123456" in sender.call_args.kwargs["json"]["textContent"]
    assert sender.call_args.kwargs["headers"]["api-key"] == "test"
    sender.side_effect = httpx.ConnectError("unavailable")
    with pytest.raises(HTTPException) as exc:
        security.send_notification_email("test@example.org", "Contact", "Message")
    assert exc.value.status_code == 503
