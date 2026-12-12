import asyncio
import gzip
import time
from collections.abc import Callable

from fastapi import Request, Response
from pydantic import BaseModel
from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from app.database import RawLog, Transaction
from app.schemas import FeedTransaction, ScenarioResult, Stats
from app.simulator import SOURCE as SIMULATOR

LATENCY_SAMPLE = 200
FEED_TRANSACTIONS = 150
FEED_ALERTS = 20
MAX_MISSED_REFRESHES = 3


class SharedSnapshot:
    """A ready-made JSON response, rebuilt in the background however many people ask for it."""

    def __init__(self, build: Callable[[], BaseModel], refresh_seconds: float):
        self._build = build
        self._refresh_seconds = refresh_seconds
        self._built_at = float("-inf")
        self._json = b""
        self._gzipped = b""
        self._refreshing: asyncio.Task | None = None

    async def respond(self, request: Request) -> Response:
        """Serve the snapshot at once, waiting only if it is missing or very old."""
        age = time.monotonic() - self._built_at
        if age >= self._refresh_seconds:
            if self._refreshing is None or self._refreshing.done():
                self._refreshing = asyncio.create_task(asyncio.to_thread(self._refresh))
            if age >= self._refresh_seconds * MAX_MISSED_REFRESHES:
                # Shielded so that one visitor leaving does not cancel it for the others.
                await asyncio.shield(self._refreshing)

        headers = {"Cache-Control": "public, max-age=1", "Vary": "Accept-Encoding"}
        content = self._json
        if "gzip" in request.headers.get("accept-encoding", ""):
            headers["Content-Encoding"] = "gzip"
            content = self._gzipped
        return Response(content, media_type="application/json", headers=headers)

    def _refresh(self) -> None:
        content = self._build().model_dump_json().encode()
        self._json, self._gzipped = content, gzip.compress(content, compresslevel=5)
        self._built_at = time.monotonic()


def recent_simulated_transactions(
    session: Session, limit: int, only_anomalies: bool = False
) -> list[FeedTransaction]:
    """Newest simulated transactions. Visitors' own text is never shown to other visitors."""
    # Plain columns, because building full ORM objects dominated the cost of the feed.
    columns = [
        getattr(RawLog if name == "raw_text" else Transaction, name)
        for name in FeedTransaction.model_fields
    ]
    query = (
        select(*columns)
        .select_from(Transaction)
        .join(RawLog)
        .where(RawLog.source == SIMULATOR)
        .order_by(Transaction.id.desc())
        .limit(limit)
    )
    if only_anomalies:
        query = query.where(Transaction.is_anomaly.is_(True))
    return [FeedTransaction.model_validate(row) for row in session.execute(query)]


def collect_stats(session: Session) -> Stats:
    """Summarise throughput, latency and detection quality over the live logs kept."""

    def count_by(column, *conditions) -> dict[str, int]:
        rows = session.execute(select(column, func.count()).where(*conditions).group_by(column))
        return dict(tuple(row) for row in rows)

    is_flagged = Transaction.is_anomaly.is_(True)
    by_detector = count_by(Transaction.detected_by, is_flagged)
    scored = session.scalar(
        select(func.count()).select_from(Transaction).where(Transaction.is_anomaly.is_not(None))
    )
    by_scenario = session.execute(
        select(
            RawLog.simulated_scenario, func.count(), func.sum(case((is_flagged, 1), else_=0))
        )
        .join(Transaction)
        .where(RawLog.source == SIMULATOR)
        .group_by(RawLog.simulated_scenario)
    ).all()
    recent = session.execute(
        select(RawLog.received_at, RawLog.processed_at)
        .where(RawLog.processed_at.is_not(None))
        .order_by(RawLog.id.desc())
        .limit(LATENCY_SAMPLE)
    ).all()
    latencies = [(processed - received).total_seconds() * 1000 for received, processed in recent]

    return Stats(
        logs_by_status=count_by(RawLog.status),
        transactions_scored=scored,
        anomalies_flagged=sum(by_detector.values()),
        anomalies_by_detector=by_detector,
        average_latency_ms=round(sum(latencies) / len(latencies), 1) if latencies else None,
        planted_anomalies={
            scenario: ScenarioResult(planted=planted, caught=caught)
            for scenario, planted, caught in by_scenario
            if scenario
        },
        false_alarms=sum(caught for scenario, _, caught in by_scenario if not scenario),
        reviews=count_by(Transaction.verdict, Transaction.verdict.is_not(None)),
    )
