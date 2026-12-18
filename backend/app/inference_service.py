"""Private inference API deployed on the Hugging Face Docker Space."""
import os
import re
import secrets
from contextlib import asynccontextmanager
from threading import Lock

from fastapi import Depends, FastAPI, Header, HTTPException
from huggingface_hub import snapshot_download
from pydantic import BaseModel, Field

from app.config import settings
from app.detection_health import detection_health
from app.pipeline import PromptShieldPipeline
from app.schemas import ScanResponse


class Inspection(BaseModel):
    prompt: str = Field(min_length=1, max_length=16000)
    policy: dict[str, bool | float | str] | None = None


def authorize(authorization: str = Header(default="")):
    expected = settings.inference_secret
    if len(expected) < 32 or not secrets.compare_digest(
        authorization.encode(), f"Bearer {expected}".encode()
    ):
        raise HTTPException(401, "Service authentication required.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    revision = os.environ["HF_MODEL_REVISION"]
    if not re.fullmatch(r"[a-f0-9]{40}", revision) or len(settings.inference_secret) < 32:
        raise RuntimeError("Pin a model commit and configure the service secret.")
    snapshot_download(
        repo_id=os.environ["HF_MODEL_REPO"],
        revision=revision,
        token=os.environ["HF_TOKEN"],
        local_dir=settings.models_dir,
        allow_patterns=[
            "transformer/config.json", "transformer/model.safetensors",
            "transformer/threshold.json", "transformer/tokenizer.json",
            "transformer/tokenizer_config.json", "attack.index", "attack_meta.json", "benign.index",
        ],
    )
    pipeline = PromptShieldPipeline(settings)
    if (pipeline.classifier_layer.active_backend != "transformer"
            or not pipeline.classifier_layer.is_loaded or not pipeline.similarity_layer.is_loaded):
        raise RuntimeError("Trained inspection models failed to load.")
    app.state.pipeline = pipeline
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
scan_lock = Lock()


@app.get("/")
def ready():
    return {"service": "FRENCH CAT", "status": "ready"}


@app.get("/health", dependencies=[Depends(authorize)])
def health():
    return detection_health(app.state.pipeline)


@app.post("/scan", dependencies=[Depends(authorize)], response_model=ScanResponse)
def scan(body: Inspection):
    with scan_lock:
        result = app.state.pipeline.scan(body.prompt, policy=body.policy)
    policy = body.policy or {}
    if policy.get("enableClassifier", True) and result.classifier_backend != "transformer":
        raise HTTPException(503, "Classifier unavailable.")
    return result
