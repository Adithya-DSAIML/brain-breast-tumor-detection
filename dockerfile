FROM python:3.12-slim AS builder

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock README.md ./

RUN uv sync --frozen --no-dev --no-install-project


FROM python:3.12-slim AS runtime

WORKDIR /app

ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONPATH="/app/src"
ENV PYTHONUNBUFFERED=1

COPY --from=builder /app/.venv /app/.venv

COPY src/ ./src/
COPY configs/ ./configs/
COPY artifacts/resnet50_best.pth ./artifacts/resnet50_best.pth
COPY frontend/ ./frontend/

EXPOSE 8000

CMD ["uvicorn", "brain_breast_tumor_detection.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
