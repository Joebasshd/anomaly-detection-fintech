import logging
from collections.abc import Iterator
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import case, func, select
from sqlalchemy.orm import Session, sessionmaker

from app.bootstrap import load_history, load_or_train_scorer
from app.config import Settings
from app.database import PENDING, RawLog, Transaction, build_engine
from app.simulator import TransactionSimulator
from app.worker import PipelineWorker

logging.basicConfig(level=logging.INFO)

LATENCY_SAMPLE = 200


class LogIn(BaseModel):
    raw_log: str = Field(
        min_length=1,
        max_length=500,
        examples=["2025-08-01 12:00:00::user1001::withdrawal::48000.00::Leeds::Pixel 6"],
    )


class LogOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    raw_text: str
    source: str
    status: str
    error: str | None
    received_at: datetime
    processed_at: datetime | None


class TransactionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    raw_log_id: int | None
    user_id: str
    timestamp: datetime
    txn_type: str
    txn_amount: float
    location: str
    device: str
    anomaly_score: float | None
    is_anomaly: bool | None
    detected_by: str | None
    explanation: str | None


class LogDetail(LogOut):
    transaction: TransactionOut | None


class SimulatorStatus(BaseModel):
    running: bool
    logs_per_second: float


class ScenarioResult(BaseModel):
    planted: int
    caught: int


class Stats(BaseModel):
    logs_by_status: dict[str, int]
    transactions_scored: int
    anomalies_flagged: int
    anomalies_by_detector: dict[str, int]
    average_latency_ms: float | None = Field(
        description=f"Arrival to score, over the last {LATENCY_SAMPLE} processed logs"
    )
    planted_anomalies: dict[str, ScenarioResult]
    false_alarms: int = Field(description="Simulated normal transactions that were flagged")


def _session(request: Request) -> Iterator[Session]:
    with request.app.state.sessions() as session:
        yield session


def _simulator(request: Request) -> TransactionSimulator:
    return request.app.state.simulator


SessionDep = Annotated[Session, Depends(_session)]
SimulatorDep = Annotated[TransactionSimulator, Depends(_simulator)]


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the API together with its background worker and simulator."""
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = build_engine(settings.database_url)
        sessions = sessionmaker(engine)
        load_history(sessions, settings.history_csv)
        scorer = load_or_train_scorer(sessions, settings.model_path)

        worker = PipelineWorker(sessions, scorer, settings.worker_poll_seconds)
        simulator = TransactionSimulator(sessions, settings.simulator_rate)
        app.state.sessions = sessions
        app.state.worker = worker
        app.state.simulator = simulator

        worker.start()
        if settings.simulator_autostart:
            simulator.start()
        yield
        simulator.stop()
        worker.stop()
        engine.dispose()

    app = FastAPI(title="Transaction Anomaly Detection", lifespan=lifespan)

    @app.get("/health")
    def health(request: Request, session: SessionDep, response: Response) -> dict:
        """Report whether the worker is alive and how many logs are waiting."""
        worker_running = request.app.state.worker.is_running
        if not worker_running:
            response.status_code = 503
        backlog = session.scalar(
            select(func.count()).select_from(RawLog).where(RawLog.status == PENDING)
        )
        return {
            "status": "ok" if worker_running else "degraded",
            "worker_running": worker_running,
            "pending_logs": backlog,
        }

    @app.post("/logs", status_code=202, response_model=LogOut)
    def submit_log(body: LogIn, session: SessionDep) -> RawLog:
        """Queue one raw log line. Follow it with GET /logs/{id}."""
        raw_log = RawLog(raw_text=body.raw_log.strip(), source="api")
        session.add(raw_log)
        session.commit()
        return raw_log

    @app.get("/logs/{log_id}", response_model=LogDetail)
    def get_log(log_id: int, session: SessionDep) -> RawLog:
        """Show a raw log's processing state and the transaction it became."""
        raw_log = session.get(RawLog, log_id)
        if raw_log is None:
            raise HTTPException(404, "Log not found")
        return raw_log

    @app.get("/logs", response_model=list[LogOut])
    def list_logs(
        session: SessionDep,
        status: Literal["pending", "processed", "rejected", "failed"] | None = None,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
    ) -> list[RawLog]:
        """List raw logs, newest first."""
        query = select(RawLog).order_by(RawLog.id.desc()).limit(limit)
        if status:
            query = query.where(RawLog.status == status)
        return session.scalars(query).all()

    @app.get("/transactions", response_model=list[TransactionOut])
    def list_transactions(
        session: SessionDep,
        user_id: str | None = None,
        is_anomaly: bool | None = None,
        before_id: Annotated[
            int | None, Query(description="Pass the last id you saw to get the next page")
        ] = None,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
    ) -> list[Transaction]:
        """List transactions, newest first."""
        query = select(Transaction).order_by(Transaction.id.desc()).limit(limit)
        if user_id:
            query = query.where(Transaction.user_id == user_id)
        if is_anomaly is not None:
            query = query.where(Transaction.is_anomaly == is_anomaly)
        if before_id is not None:
            query = query.where(Transaction.id < before_id)
        return session.scalars(query).all()

    @app.get("/transactions/{transaction_id}", response_model=TransactionOut)
    def get_transaction(transaction_id: int, session: SessionDep) -> Transaction:
        """Show one transaction with its score and explanation."""
        transaction = session.get(Transaction, transaction_id)
        if transaction is None:
            raise HTTPException(404, "Transaction not found")
        return transaction

    @app.get("/stats")
    def stats(session: SessionDep) -> Stats:
        """Summarise throughput, latency and detection quality."""
        return _collect_stats(session)

    @app.get("/simulator")
    def simulator_status(simulator: SimulatorDep) -> SimulatorStatus:
        """Show whether simulated traffic is flowing."""
        return SimulatorStatus(running=simulator.is_running, logs_per_second=simulator.rate)

    @app.post("/simulator/start")
    def start_simulator(
        simulator: SimulatorDep,
        logs_per_second: Annotated[float | None, Query(ge=0.1, le=20)] = None,
    ) -> SimulatorStatus:
        """Start simulated traffic, or change its speed."""
        simulator.start(logs_per_second)
        return SimulatorStatus(running=simulator.is_running, logs_per_second=simulator.rate)

    @app.post("/simulator/stop")
    def stop_simulator(simulator: SimulatorDep) -> SimulatorStatus:
        """Pause simulated traffic. Queued logs still get processed."""
        simulator.stop()
        return SimulatorStatus(running=simulator.is_running, logs_per_second=simulator.rate)

    return app


def _collect_stats(session: Session) -> Stats:
    by_status = session.execute(select(RawLog.status, func.count()).group_by(RawLog.status)).all()
    by_detector = session.execute(
        select(Transaction.detected_by, func.count())
        .where(Transaction.is_anomaly.is_(True))
        .group_by(Transaction.detected_by)
    ).all()
    scored = session.scalar(
        select(func.count()).select_from(Transaction).where(Transaction.is_anomaly.is_not(None))
    )
    caught = func.sum(case((Transaction.is_anomaly.is_(True), 1), else_=0))
    by_scenario = session.execute(
        select(RawLog.simulated_scenario, func.count(), caught)
        .join(Transaction)
        .where(RawLog.source == "simulator")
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
        logs_by_status=dict(tuple(row) for row in by_status),
        transactions_scored=scored,
        anomalies_flagged=sum(count for _, count in by_detector),
        anomalies_by_detector=dict(tuple(row) for row in by_detector),
        average_latency_ms=round(sum(latencies) / len(latencies), 1) if latencies else None,
        planted_anomalies={
            scenario: ScenarioResult(planted=planted, caught=flagged)
            for scenario, planted, flagged in by_scenario
            if scenario
        },
        false_alarms=sum(flagged for scenario, _, flagged in by_scenario if not scenario),
    )


app = create_app()
