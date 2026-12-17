FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY ops/requirements.txt /app/ops/requirements.txt
RUN pip install --no-cache-dir -r ops/requirements.txt
COPY core /app/core
COPY ops /app/ops
RUN python -m ops --help
ENTRYPOINT ["python", "-m", "ops"]
CMD ["--help"]
