from app.schemas import HealthResponse


def detection_health(pipeline) -> HealthResponse:
    classifier = pipeline.classifier_layer
    fully_loaded = classifier.is_loaded and pipeline.similarity_layer.is_loaded
    artifact = classifier.transformer_model_path if classifier.active_backend == "transformer" else classifier.model_path
    return HealthResponse(
        status="ok" if fully_loaded else "degraded",
        version=pipeline.cfg.version,
        layers_loaded=pipeline.loaded_layers,
        models={
            "classifier": f"{classifier.active_backend}:{artifact.name}" if classifier.is_loaded else None,
            "classifier_requested": classifier.backend,
            "similarity": (
                pipeline.similarity_layer.model_name
                if pipeline.similarity_layer.is_loaded
                else None
            ),
            "similarity_mode": pipeline.cfg.similarity_mode,
            "llm_judge": (
                pipeline.llm_judge.model
                if pipeline.llm_judge._get_client() is not None
                else None
            ),
            "fully_operational_detection": fully_loaded,
            "detection_mode": "full" if fully_loaded else "rules-only/degraded",
        },
    )
