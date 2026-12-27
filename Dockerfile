FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system app \
    && useradd --system --gid app --home-dir /app app

RUN pip install --no-cache-dir \
    numpy==1.26.4 \
    polars==2.2.0 \
    omegaconf==2.4.0 \
    catboost==1.2.7 \
    implicit==0.7.3 \
    scipy==1.17.1 \
    threadpoolctl==3.8.0 \
    fastapi==0.168.4 \
    uvicorn==0.58.0 \
    httpx==0.29.0 \
    pydantic==2.14.4 \
    starlette==1.11.2

COPY --chown=app:app main.py README.md pyproject.toml environment.yml config.yaml /app/
COPY --chown=app:app configs /app/configs
COPY --chown=app:app src /app/src

USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).status == 200 else 1)"

CMD ["python", "-m", "main", "--config", "configs/personal_api_docker.yaml", "--stage", "serve"]


FROM base AS test

USER root

RUN pip install --no-cache-dir \
    pytest==9.2.0 \
    optuna==5.1.0 \
    shap==0.46.0 \
    mlflow==3.19.0 \
    lightgbm==4.7.0 \
    scikit-learn==1.9.1 \
    psutil==7.2.2 \
    bm25s==0.3.17 \
    faiss-cpu==1.16.1

COPY --chown=app:app reports /app/reports
COPY --chown=app:app tests /app/tests

USER app

CMD ["pytest", "-q"]
