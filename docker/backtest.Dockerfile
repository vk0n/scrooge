FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV SCROOGE_RUNTIME_MODE=backtest
ENV SCROOGE_CONFIG_PATH=/app/config/backtest.yaml

WORKDIR /app

COPY requirements/bot.txt /app/requirements/bot.txt
COPY requirements/backtest.txt /app/requirements/backtest.txt
RUN pip install --no-cache-dir -r /app/requirements/backtest.txt

COPY main.py /app/
COPY config/backtest.yaml config/compare*.yaml config/param_grid*.yaml config/spot_backtest.template.yaml /app/config/
COPY core /app/core
COPY bot /app/bot
COPY backtest /app/backtest
COPY api /app/api
COPY docker/backtest_entrypoint.sh /app/docker/backtest_entrypoint.sh

CMD ["python", "main.py"]
