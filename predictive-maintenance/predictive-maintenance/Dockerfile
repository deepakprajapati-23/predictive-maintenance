# One image, three roles (trainer / producer / api) selected by the compose `command`.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY pdm ./pdm

RUN useradd --create-home --uid 1000 pdm && mkdir -p /models && chown pdm /models
USER pdm

ENV MODEL_PATH=/models/model.joblib
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health', timeout=2).status == 200 else 1)"

CMD ["uvicorn", "pdm.api:app", "--host", "0.0.0.0", "--port", "8000"]
