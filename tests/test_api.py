import time

import pytest
from fastapi.testclient import TestClient

from app.api import create_app


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as client:
        yield client


def wait_for(condition, timeout=15):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if result := condition():
            return result
        time.sleep(0.02)
    pytest.fail("Timed out waiting for the pipeline")


def test_submitted_log_is_scored_in_the_background(client):
    response = client.post(
        "/logs",
        json={"raw_log": "2025-08-01 12:00:00::user1001::withdrawal::48000.00::Leeds::Pixel 6"},
    )
    assert response.status_code == 202
    assert response.json()["status"] == "pending"

    def finished():
        log = client.get(f"/logs/{response.json()['id']}").json()
        return log if log["status"] != "pending" else None

    transaction = wait_for(finished)["transaction"]
    assert transaction["is_anomaly"] is True
    assert client.get(f"/transactions/{transaction['id']}").json() == transaction
    assert client.get("/transactions", params={"is_anomaly": True}).json() == [transaction]


def test_paging_returns_older_transactions(client):
    first = client.get("/transactions", params={"limit": 2}).json()
    second = client.get("/transactions", params={"limit": 2, "before_id": first[-1]["id"]}).json()
    assert [t["id"] for t in first + second] == sorted(
        (t["id"] for t in first + second), reverse=True
    )
    assert len({t["id"] for t in first + second}) == 4


def test_simulator_can_be_started_and_stopped(client):
    assert client.get("/simulator").json()["running"] is False
    started = client.post("/simulator/start", params={"logs_per_second": 20}).json()
    assert started == {"running": True, "logs_per_second": 20}
    wait_for(lambda: client.get("/stats").json()["transactions_scored"] > 3)
    assert client.post("/simulator/stop").json()["running"] is False


def test_health_reports_a_dead_worker(client):
    assert client.get("/health").json()["status"] == "ok"
    client.app.state.worker.stop()
    assert client.get("/health").status_code == 503


@pytest.mark.parametrize("path", ["/logs/999999", "/transactions/999999"])
def test_unknown_ids_return_404(client, path):
    assert client.get(path).status_code == 404


@pytest.mark.parametrize("raw_log", ["", "x" * 501])
def test_empty_and_oversized_logs_are_refused(client, raw_log):
    assert client.post("/logs", json={"raw_log": raw_log}).status_code == 422
