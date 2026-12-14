FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PERMISENSE_DATA_DIR=/app/data PERMISENSE_RESULTS_DIR=/app/results
WORKDIR /app

# Run as an unprivileged user.
RUN useradd --create-home --uid 10001 permisense

COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts
RUN pip install --no-cache-dir ".[postgres,apk]" gunicorn

# Data is fetched and prepared at build time so the image starts ready to use.
RUN python scripts/download_data.py && permisense prepare > /dev/null && permisense baselines --skip-leakage > /dev/null \
    && chown -R permisense /app
USER permisense

EXPOSE 8000
# Inside the container the server must listen on all interfaces; docker-compose
# publishes it on the host's 127.0.0.1 only.
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "1", "--threads", "4", "--timeout", "180", "permisense.wsgi:app"]
