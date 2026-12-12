from datetime import timedelta

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import OperationalError

from app.database import (
    FAILED,
    FRAUD,
    LEGITIMATE,
    PENDING,
    PROCESSED,
    REJECTED,
    RawLog,
    Transaction,
)
from app.simulator import TransactionSimulator
from app.worker import PipelineWorker

USER = "user1001"


@pytest.fixture
def worker(sessions, scorer):
    return PipelineWorker(sessions, scorer, poll_seconds=0.01, logs_kept=20_000)


@pytest.fixture
def next_day(sessions):
    with sessions() as session:
        last = session.scalar(
            select(func.max(Transaction.timestamp)).where(Transaction.user_id == USER)
        )
    return (last + timedelta(days=1)).replace(hour=12, minute=0, second=0)


def process(sessions, worker, *lines):
    with sessions.begin() as session:
        logs = [RawLog(raw_text=line, source="test") for line in lines]
        session.add_all(logs)
        session.flush()
        ids = [log.id for log in logs]
    worker.process_pending()
    with sessions() as session:
        results = [session.get(RawLog, log_id) for log_id in ids]
        for log in results:
            _ = log.transaction
        return results


def line(when, amount=2500.0, location="Leeds", device="Pixel 6"):
    return f"{when}::{USER}::deposit::{amount}::{location}::{device}"


def review(sessions, log, verdict):
    with sessions.begin() as session:
        session.get(Transaction, log.transaction.id).verdict = verdict


def test_ordinary_transaction_is_not_flagged(sessions, worker, next_day):
    [log] = process(sessions, worker, line(next_day))
    assert log.status == PROCESSED
    assert log.transaction.is_anomaly is False
    assert log.transaction.explanation is None


def test_amount_spike_is_flagged_by_the_rules(sessions, worker, next_day):
    [log] = process(sessions, worker, line(next_day, amount=48000.0))
    assert "rules" in log.transaction.detected_by
    assert "standard deviations above" in log.transaction.explanation


def test_unfamiliar_place_and_device_are_flagged_by_the_model(sessions, worker, next_day):
    [log] = process(sessions, worker, line(next_day, location="Lagos", device="Rooted Device"))
    assert log.transaction.detected_by == "model"
    assert "never transacted in Lagos" in log.transaction.explanation


def test_burst_is_flagged_from_the_fifth_transaction(sessions, worker, next_day):
    logs = process(
        sessions, worker, *(line(next_day + timedelta(seconds=30 * i)) for i in range(6))
    )
    by_rules = ["rules" in (log.transaction.detected_by or "") for log in logs]
    assert by_rules == [False, False, False, False, True, True]


def test_flagged_spike_does_not_shift_the_baseline(sessions, worker, next_day):
    logs = process(
        sessions,
        worker,
        *(line(next_day + timedelta(days=i), amount=48000.0) for i in range(5)),
    )
    assert all(log.transaction.is_anomaly for log in logs)


def test_unreadable_line_is_rejected_and_the_next_one_still_processes(sessions, worker, next_day):
    bad, good = process(sessions, worker, "MALFORMED_LOG", line(next_day))
    assert (bad.status, good.status) == (REJECTED, PROCESSED)
    assert "timestamp" in bad.error
    assert bad.transaction is None


def test_unexpected_error_marks_only_that_log_failed(sessions, worker, next_day, monkeypatch):
    def explode(*_):
        raise RuntimeError("boom")

    monkeypatch.setattr(worker.scorer, "score", explode)
    [log] = process(sessions, worker, line(next_day))
    assert (log.status, log.error) == (FAILED, "RuntimeError: boom")
    assert log.transaction is None


def test_database_outage_leaves_the_log_pending(sessions, worker, next_day, monkeypatch):
    def locked(*_):
        raise OperationalError("select", {}, Exception("database is locked"))

    monkeypatch.setattr(worker.scorer, "score", locked)
    with pytest.raises(OperationalError):
        process(sessions, worker, line(next_day))
    with sessions() as session:
        assert session.scalar(select(RawLog.status)) == PENDING

    monkeypatch.undo()
    worker.process_pending()
    with sessions() as session:
        assert session.scalar(select(RawLog.status)) == PROCESSED


def test_foreign_amounts_are_compared_in_pounds(sessions, worker, next_day):
    [log] = process(
        sessions, worker, f"usr:{USER}|deposit|$1000.00|Leeds|{next_day}|Pixel 6"
    )
    txn = log.transaction
    assert (txn.txn_amount, txn.currency, txn.amount_gbp) == (1000.0, "USD", 740.0)


def test_absurd_amount_is_rejected(sessions, worker, next_day):
    [log] = process(sessions, worker, line(next_day, amount="9" * 400 + ".0"))
    assert log.status == REJECTED


def test_marking_an_alert_legitimate_teaches_the_baseline(sessions, worker, next_day):
    unfamiliar = {"location": "Lagos", "device": "Rooted Device"}
    [first] = process(sessions, worker, line(next_day, **unfamiliar))
    [second] = process(sessions, worker, line(next_day + timedelta(days=1), **unfamiliar))
    assert second.transaction.is_anomaly is True

    review(sessions, first, LEGITIMATE)
    [third] = process(sessions, worker, line(next_day + timedelta(days=2), **unfamiliar))
    assert third.transaction.is_anomaly is False


def test_confirmed_fraud_is_removed_from_the_baseline(sessions, worker, next_day):
    [missed] = process(sessions, worker, line(next_day, location="Lagos"))
    review(sessions, missed, FRAUD)
    with sessions() as session:
        assert session.get(Transaction, missed.transaction.id).is_trusted is False


def test_prune_keeps_history_and_only_the_newest_live_logs(sessions, scorer, next_day):
    worker = PipelineWorker(sessions, scorer, poll_seconds=0.01, logs_kept=2)
    with sessions() as session:
        history_size = session.scalar(select(func.count()).select_from(Transaction))
    logs = process(
        sessions, worker, *(line(next_day + timedelta(days=i)) for i in range(5))
    )
    worker.prune()
    with sessions() as session:
        assert session.scalars(select(RawLog.id).order_by(RawLog.id)).all() == [
            logs[3].id,
            logs[4].id,
        ]
        assert session.scalar(select(func.count()).select_from(Transaction)) == history_size + 2


def test_simulated_traffic_is_detected_without_flooding_alerts(sessions, worker):
    simulator = TransactionSimulator(sessions, rate=1, seed=7)
    with sessions.begin() as session:
        for _ in range(1000):
            session.add_all(simulator.next_logs())
    while worker.process_pending():
        pass

    with sessions() as session:
        rows = session.execute(
            select(RawLog.simulated_scenario, Transaction.is_anomaly).join(Transaction)
        ).all()
        statuses = set(session.scalars(select(RawLog.status)))
    normal = [flagged for scenario, flagged in rows if scenario is None]
    one_off = [flagged for scenario, flagged in rows if scenario not in (None, "velocity_burst")]
    assert statuses == {PROCESSED, REJECTED}
    assert sum(normal) / len(normal) < 0.03
    assert one_off and sum(one_off) / len(one_off) > 0.9
