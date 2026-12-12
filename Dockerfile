FROM python:3.13-slim

WORKDIR /srv
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app app
COPY frontend frontend
COPY common common
COPY datasets/synthetic_dirty_transaction_logs.csv datasets/

RUN useradd --create-home appuser && mkdir data && chown appuser data
USER appuser

# Training takes minutes on the small CPUs of free hosts, which restart often.
RUN python -m app.bootstrap

EXPOSE 8000
# One process only: the worker and simulator run inside it. Hosts set PORT themselves.
CMD ["sh", "-c", "exec uvicorn app.api:app --host 0.0.0.0 --port ${PORT:-8000} --no-access-log"]
