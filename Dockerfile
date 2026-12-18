FROM python:3.11-slim

WORKDIR /app
RUN pip install --no-cache-dir uv

COPY pyproject.toml README.md ./
COPY src ./src
COPY datasets ./datasets

RUN uv pip install --system --no-cache ".[ui]"

EXPOSE 8000 8501
CMD ["trusteval", "check"]
