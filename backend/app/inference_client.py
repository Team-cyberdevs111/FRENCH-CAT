"""HTTP client for the optional standalone inference service."""
import httpx
from fastapi import HTTPException
from pydantic import ValidationError

from app.config import Settings
from app.schemas import HealthResponse, ScanResponse


class RemotePipeline:
    def __init__(self, config: Settings):
        self.url = config.inference_url
        self.headers = {"Authorization": f"Bearer {config.inference_secret}"}

    def health(self) -> HealthResponse:
        try:
            response = httpx.get(f"{self.url}/health", headers=self.headers, timeout=8)
            response.raise_for_status()
            return HealthResponse.model_validate_json(response.content)
        except (httpx.HTTPError, ValidationError):
            return HealthResponse(
                status="degraded", version="remote", layers_loaded=[],
                models={"fully_operational_detection": False, "detection_mode": "unavailable"},
            )

    def scan(self, prompt: str, policy: dict | None = None) -> ScanResponse:
        try:
            response = httpx.post(
                f"{self.url}/scan", headers=self.headers,
                json={"prompt": prompt, "policy": policy}, timeout=75,
            )
            response.raise_for_status()
            result = ScanResponse.model_validate_json(response.content)
            if (policy or {}).get("enableClassifier", True) and result.classifier_backend != "transformer":
                raise HTTPException(status_code=503, detail="The trained classifier is unavailable.")
            return result
        except (httpx.HTTPError, ValidationError):
            raise HTTPException(
                status_code=503,
                detail="The inspection service is unavailable or starting up. Please try again shortly.",
            ) from None
