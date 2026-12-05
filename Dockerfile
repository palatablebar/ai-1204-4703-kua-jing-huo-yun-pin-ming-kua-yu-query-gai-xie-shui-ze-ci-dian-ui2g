FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    FREIGHT_HS_DB=/app/data/tariff_vault.sqlite3 \
    FREIGHT_HS_PORT=8000

WORKDIR /app

COPY pyproject.toml requirements.txt ./
COPY configs ./configs
COPY sample_data ./sample_data
COPY src ./src
COPY tests ./tests

RUN mkdir -p /app/data

EXPOSE 8000

CMD ["python", "-m", "freight_hs_query.server", "--host", "0.0.0.0", "--port", "8000"]
