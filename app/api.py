import logging
import math
from collections.abc import Iterator
from contextlib import asynccontextmanager
from functools import partial
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from app.bootstrap import load_history, load_or_train_scorer, train_in_separate_process
from app.config import PROJECT_ROOT, Settings
from app.database import PENDING, RawLog, Transaction, build_engine
from app.reports import (
    FEED_ALERTS,
    FEED_TRANSACTIONS,
    SharedSnapshot,
    collect_stats,
    recent_simulated_transactions,
)
from app.retraining import Retrainer
from app.schemas import (
    Feed,
    LogDetail,
    LogIn,
    LogOut,
    ModelStatus,
    ReviewIn,
    SimulatorStatus,
    Stats,
    TransactionOut,
)
from app.simulator import TransactionSimulator
from app.worker import PipelineWorker

logging.basicConfig(level=logging.INFO)

FRONTEND_DIR = PROJECT_ROOT / "frontend"


class Services:
    """The long-lived parts of the system, shared by every request."""

    def __init__(self, settings: Settings):
        self._engine = build_engine(settings.database_url)
        self.sessions = sessionmaker(self._engine)
        load_history(self.sessions, settings.history_csv)
        self.worker = PipelineWorker(
            self.sessions,
            load_or_train_scorer(self.sessions, settings.model_path),
            settings.worker_poll_seconds,
            settings.live_logs_kept,
        )
        self.simulator = TransactionSimulator(self.sessions, settings.simulator_rate)
        self.retrainer = Retrainer(
            train=partial(
                train_in_separate_process, settings.database_url, settings.model_path
            ),
            deploy=self._deploy_scorer,
            cooldown_seconds=settings.retrain_cooldown_seconds,
        )
        self.stats_snapshot = SharedSnapshot(self._build_stats, settings.snapshot_seconds)
        self.feed_snapshot = SharedSnapshot(self._build_feed, settings.snapshot_seconds)

    def start(self, with_simulator: bool) -> None:
        self.worker.start()
        if with_simulator:
            self.simulator.start()

    def stop(self) -> None:
        self.simulator.stop()
        self.worker.stop()
        self.retrainer.join()
        self._engine.dispose()

    def simulator_status(self) -> SimulatorStatus:
        return SimulatorStatus(
            running=self.simulator.is_running, logs_per_second=self.simulator.rate
        )

    def model_status(self) -> ModelStatus:
        return ModelStatus(
            trained_at=self.worker.scorer.trained_at,
            trained_on=self.worker.scorer.trained_on,
            retraining=self.retrainer.is_running,
        )

    def _deploy_scorer(self, scorer) -> None:
        self.worker.scorer = scorer

    def _build_stats(self) -> Stats:
        with self.sessions() as session:
            return collect_stats(session)

    def _build_feed(self) -> Feed:
        with self.sessions() as session:
            return Feed(
                stats=collect_stats(session),
                simulator=self.simulator_status(),
                model=self.model_status(),
                transactions=recent_simulated_transactions(session, FEED_TRANSACTIONS),
                alerts=recent_simulated_transactions(session, FEED_ALERTS, only_anomalies=True),
            )


def _services(request: Request) -> Services:
    return request.app.state.services


ServicesDep = Annotated[Services, Depends(_services)]


def _session(services: ServicesDep) -> Iterator[Session]:
    with services.sessions() as session:
        yield session


SessionDep = Annotated[Session, Depends(_session)]


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the API together with its background worker and simulator."""
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        services = Services(settings)
        app.state.services = services
        services.start(with_simulator=settings.simulator_autostart)
        yield
        services.stop()

    app = FastAPI(title="Transaction Anomaly Detection", lifespan=lifespan)
    # The API is public and uses no cookies, so any website may call it.
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
    )

    def require_simulator_control() -> None:
        if not settings.allow_simulator_control:
            raise HTTPException(403, "Simulator controls are switched off on this server")

    simulator_control = [Depends(require_simulator_control)]

    @app.get("/health")
    def health(services: ServicesDep, session: SessionDep, response: Response) -> dict:
        """Report whether the worker is alive and how many logs are waiting."""
        worker_running = services.worker.is_running
        if not worker_running:
            response.status_code = 503
        return {
            "status": "ok" if worker_running else "degraded",
            "worker_running": worker_running,
            "pending_logs": _count_pending(session),
        }

    @app.get("/feed", response_model=Feed)
    async def feed(request: Request) -> Response:
        """Return everything the dashboard shows, at most a few seconds old."""
        return await request.app.state.services.feed_snapshot.respond(request)

    @app.get("/stats", response_model=Stats)
    async def stats(request: Request) -> Response:
        """Summarise throughput, latency and detection quality, at most a few seconds old."""
        return await request.app.state.services.stats_snapshot.respond(request)

    @app.post("/logs", status_code=202, response_model=LogOut)
    def submit_log(body: LogIn, session: SessionDep) -> RawLog:
        """Queue one raw log line. Follow it with GET /logs/{id}."""
        if _count_pending(session) >= settings.max_pending_logs:
            raise HTTPException(
                503, "The queue is full, please try again shortly", headers={"Retry-After": "5"}
            )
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
        return _find_transaction(session, transaction_id)

    @app.put("/transactions/{transaction_id}/review", response_model=TransactionOut)
    def review_transaction(
        transaction_id: int, body: ReviewIn, session: SessionDep
    ) -> Transaction:
        """Record a verdict. It changes the user's baseline now and the model when it retrains."""
        transaction = _find_transaction(session, transaction_id)
        if transaction.raw_log_id is None:
            raise HTTPException(409, "Historical transactions cannot be reviewed")
        transaction.verdict = body.verdict
        session.commit()
        return transaction

    @app.get("/model")
    def model_status(services: ServicesDep) -> ModelStatus:
        """Show when the model was trained and whether it is retraining."""
        return services.model_status()

    @app.post("/model/retrain", status_code=202)
    def retrain(services: ServicesDep) -> ModelStatus:
        """Retrain in the background, leaving out confirmed fraud and including false alarms."""
        wait_seconds = services.retrainer.start()
        if wait_seconds:
            raise HTTPException(
                429,
                "The model was retrained moments ago or is retraining now",
                headers={"Retry-After": str(math.ceil(wait_seconds))},
            )
        return services.model_status()

    @app.get("/simulator")
    def simulator_status(services: ServicesDep) -> SimulatorStatus:
        """Show whether simulated traffic is flowing."""
        return services.simulator_status()

    @app.post("/simulator/start", dependencies=simulator_control)
    def start_simulator(
        services: ServicesDep,
        logs_per_second: Annotated[float | None, Query(ge=0.1, le=20)] = None,
    ) -> SimulatorStatus:
        """Start simulated traffic, or change its speed."""
        services.simulator.start(logs_per_second)
        return services.simulator_status()

    @app.post("/simulator/stop", dependencies=simulator_control)
    def stop_simulator(services: ServicesDep) -> SimulatorStatus:
        """Pause simulated traffic. Queued logs still get processed."""
        services.simulator.stop()
        return services.simulator_status()

    # Mounted last so that it only handles paths the API does not.
    if FRONTEND_DIR.is_dir():
        app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="dashboard")
    return app


def _count_pending(session: Session) -> int:
    return session.scalar(
        select(func.count()).select_from(RawLog).where(RawLog.status == PENDING)
    )


def _find_transaction(session: Session, transaction_id: int) -> Transaction:
    transaction = session.get(Transaction, transaction_id)
    if transaction is None:
        raise HTTPException(404, "Transaction not found")
    return transaction


app = create_app()
