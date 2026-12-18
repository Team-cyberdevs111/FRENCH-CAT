"""Publish only the inference code and the nine expected model artifacts."""
from pathlib import Path
from huggingface_hub import CommitOperationAdd, HfApi

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT.parent / "backend"
MODEL_FILES = [
    "transformer/config.json", "transformer/model.safetensors",
    "transformer/threshold.json", "transformer/tokenizer.json",
    "transformer/tokenizer_config.json", "attack.index", "benign.index",
    "attack_meta.json", "baseline.joblib",
]
APP_FILES = [
    "__init__.py", "config.py", "schemas.py", "pipeline.py", "detection_health.py",
    "inference_service.py", "layers/__init__.py", "layers/classifier.py",
    "layers/normalizer.py", "layers/rules.py", "layers/similarity.py",
    "layers/llm_judge.py",
]


def publish(owner):
    api = HfApi()
    if api.whoami()["name"].lower() != owner.lower():
        raise SystemExit("Hugging Face account does not match the selected owner.")
    model = f"{owner}/FRENCH-CAT-Firewall"
    space = f"{owner}/FRENCH-CAT-Inference"
    api.create_repo(model, repo_type="model", private=True, exist_ok=True)
    if not api.model_info(model).private:
        raise SystemExit("Refusing to upload weights to a public model repository.")
    files = [
        CommitOperationAdd(path_in_repo=name, path_or_fileobj=BACKEND / "models" / name)
        for name in MODEL_FILES
    ]
    revision = api.create_commit(
        repo_id=model, operations=files, commit_message="Publish trained FRENCH CAT model bundle",
    ).oid
    print("Model revision", revision, flush=True)
    api.add_space_variable(space, "HF_MODEL_REPO", model)
    api.add_space_variable(space, "HF_MODEL_REVISION", revision)
    service = [
        CommitOperationAdd(path_in_repo=name, path_or_fileobj=ROOT / name)
        for name in ("Dockerfile", "requirements.txt", "README.md")
    ]
    service.extend(
        CommitOperationAdd(path_in_repo=f"app/{name}", path_or_fileobj=BACKEND / "app" / name)
        for name in APP_FILES
    )
    api.create_commit(repo_id=space, repo_type="space", operations=service,
                      commit_message="Serve authenticated FRENCH CAT inference with Docker")
    print(f"https://huggingface.co/spaces/{space}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--owner", required=True)
    publish(parser.parse_args().owner)
