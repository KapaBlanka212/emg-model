FROM python:3.11-slim-bookworm
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MODEL_PATH=/models/model.onnx
COPY --from=ghcr.io/astral-sh/uv:0.11.18 /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --only-group api --no-python-downloads --no-cache
ENV PATH="/app/.venv/bin:$PATH"
COPY api/app.py api/schemas.py ./api/
USER 65532:65532
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
