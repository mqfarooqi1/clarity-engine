FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CLARITY_DATA_DIR=/demo
WORKDIR /app
COPY pyproject.toml README.md LICENSE clarity_engine_mcp.py label_audit.py embeddings.py ./
RUN python -m pip install --no-cache-dir .
COPY examples/support-labels.csv /demo/support-labels.csv

USER 10001
CMD ["clarity-engine-mcp"]
