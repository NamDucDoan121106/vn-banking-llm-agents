FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TZ=Asia/Ho_Chi_Minh \
    WEB_HOST=0.0.0.0 \
    WEB_PORT=8501 \
    AUTO_SYNC_MINUTES=30

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    tzdata \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN grep -v '^vnstock' requirements.txt > /tmp/requirements-docker.txt \
    && pip install --no-cache-dir -r /tmp/requirements-docker.txt \
    && rm -f /tmp/requirements-docker.txt

COPY src ./src
COPY data ./data
COPY outputs ./outputs
COPY config ./config
COPY docs ./docs
COPY design-system ./design-system
COPY extension ./extension
COPY notebooks ./notebooks

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8501/api/health || exit 1

CMD ["python", "-m", "src.web.server"]
