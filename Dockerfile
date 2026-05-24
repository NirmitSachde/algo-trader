FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ curl supervisor && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.cargo/bin:$PATH"

COPY pyproject.toml uv.lock* ./
RUN uv sync --frozen --no-dev 2>/dev/null || uv sync --no-dev

COPY src/ ./src/
COPY supervisord.conf ./

RUN mkdir -p data/historical data/results

ENV PYTHONPATH=/app/src
ENV PYTHONUNBUFFERED=1

CMD ["supervisord", "-c", "supervisord.conf"]
