FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 HOME=/home/user OMP_NUM_THREADS=2 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
RUN useradd --create-home --uid 1000 user && apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /home/user/service
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt
COPY --chown=user:user app ./app
USER user
ENV MODELS_DIR=/home/user/models
EXPOSE 7860
CMD ["uvicorn", "app.inference_service:app", "--host", "0.0.0.0", "--port", "7860"]
