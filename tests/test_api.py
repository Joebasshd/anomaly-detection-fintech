import time
from dataclasses import replace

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
    client.app.state.services.worker.stop()
    assert client.get("/health").status_code == 503


@pytest.mark.parametrize("path", ["/logs/999999", "/transactions/999999"])
def test_unknown_ids_return_404(client, path):
    assert client.get(path).status_code == 404


@pytest.mark.parametrize("raw_log", ["", "x" * 501, "user1001\x00"])
def test_unstorable_logs_are_refused(client, raw_log):
    assert client.post("/logs", json={"raw_log": raw_log}).status_code == 422


def submit(client, raw_log):
    log_id = client.post("/logs", json={"raw_log": raw_log}).json()["id"]

    def finished():
        log = client.get(f"/logs/{log_id}").json()
        return log if log["status"] != "pending" else None

    return wait_for(finished)


def test_review_is_saved_and_can_be_undone(client):
    log = submit(client, "2025-08-01 12:00:00::user1001::withdrawal::48000.00::Leeds::Pixel 6")
    path = f"/transactions/{log['transaction']['id']}/review"
    assert client.put(path, json={"verdict": "fraud"}).json()["verdict"] == "fraud"
    assert client.get("/stats").json()["reviews"] == {"fraud": 1}
    assert client.put(path, json={"verdict": None}).json()["verdict"] is None
    assert client.put(path, json={"verdict": "maybe"}).status_code == 422


def test_historical_transactions_cannot_be_reviewed(client):
    assert client.put("/transactions/1/review", json={"verdict": "fraud"}).status_code == 409


def test_retraining_replaces_the_model_and_then_cools_down(client):
    before = client.get("/model").json()["trained_at"]
    assert client.post("/model/retrain").status_code == 202
    assert client.post("/model/retrain").status_code == 429
    wait_for(lambda: not client.get("/model").json()["retraining"], timeout=60)
    assert client.get("/model").json()["trained_at"] > before
    refused = client.post("/model/retrain")
    assert refused.status_code == 429
    assert 0 < int(refused.headers["retry-after"]) <= 60


def test_visitor_text_never_reaches_the_shared_feed(client):
    log = submit(client, "2025-08-01 12:00:00::user1001::withdrawal::48000.00::Rude::Words")
    assert log["transaction"]["is_anomaly"] is True
    response = client.get("/feed")
    assert response.json()["stats"]["transactions_scored"] == 1
    assert response.json()["alerts"] == response.json()["transactions"] == []
    assert "Rude" not in response.text


def test_feed_compresses_only_when_asked(client):
    compressed = client.get("/feed", headers={"accept-encoding": "gzip"})
    plain = client.get("/feed", headers={"accept-encoding": "identity"})
    assert compressed.headers["content-encoding"] == "gzip"
    assert "content-encoding" not in plain.headers
    assert compressed.json().keys() == plain.json().keys()


def test_other_websites_may_call_the_api(client):
    response = client.options(
        "/transactions/1/review",
        headers={"origin": "https://demo.netlify.app", "access-control-request-method": "PUT"},
    )
    assert response.headers["access-control-allow-origin"] == "*"


def test_full_queue_refuses_new_logs(settings):
    with TestClient(create_app(replace(settings, max_pending_logs=0))) as client:
        response = client.post("/logs", json={"raw_log": "hello"})
    assert response.status_code == 503
    assert "retry-after" in response.headers


def test_simulator_controls_can_be_switched_off(settings):
    with TestClient(create_app(replace(settings, allow_simulator_control=False))) as client:
        assert client.post("/simulator/stop").status_code == 403
        assert client.get("/simulator").status_code == 200
