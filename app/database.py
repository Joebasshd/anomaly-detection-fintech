from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import ForeignKey, Index, String, Text, create_engine, event
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

PENDING = "pending"
PROCESSED = "processed"
REJECTED = "rejected"
FAILED = "failed"

FRAUD = "fraud"
LEGITIMATE = "legitimate"


def utc_now() -> datetime:
    """Current UTC time without tzinfo, because SQLite drops timezone information."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


class RawLog(Base):
    """A log line exactly as it arrived, plus its processing state."""

    __tablename__ = "raw_logs"

    id: Mapped[int] = mapped_column(primary_key=True)
    raw_text: Mapped[str] = mapped_column(Text)
    source: Mapped[str] = mapped_column(String(20))
    simulated_scenario: Mapped[str | None] = mapped_column(String(40))
    status: Mapped[str] = mapped_column(String(20), default=PENDING)
    error: Mapped[str | None] = mapped_column(Text)
    received_at: Mapped[datetime] = mapped_column(default=utc_now)
    processed_at: Mapped[datetime | None]

    transaction: Mapped["Transaction | None"] = relationship(back_populates="raw_log")

    __table_args__ = (Index("ix_raw_logs_status_id", "status", "id"),)


class Transaction(Base):
    """A parsed transaction. Historical rows have no raw_log and no score."""

    __tablename__ = "transactions"

    id: Mapped[int] = mapped_column(primary_key=True)
    raw_log_id: Mapped[int | None] = mapped_column(ForeignKey("raw_logs.id"), unique=True)
    user_id: Mapped[str] = mapped_column(String(40))
    timestamp: Mapped[datetime]
    txn_type: Mapped[str] = mapped_column(String(20))
    txn_amount: Mapped[float]
    currency: Mapped[str] = mapped_column(String(3))
    amount_gbp: Mapped[float]
    location: Mapped[str] = mapped_column(String(100))
    device: Mapped[str] = mapped_column(String(500))
    anomaly_score: Mapped[float | None]
    is_anomaly: Mapped[bool | None] = mapped_column(index=True)
    detected_by: Mapped[str | None] = mapped_column(String(20))
    explanation: Mapped[str | None] = mapped_column(Text)

    verdict: Mapped[str | None] = mapped_column(String(20))

    raw_log: Mapped[RawLog | None] = relationship(back_populates="transaction")

    __table_args__ = (Index("ix_transactions_user_timestamp", "user_id", "timestamp"),)

    @property
    def is_trusted(self) -> bool:
        """Whether this counts as normal behaviour; a reviewer's verdict overrides the detectors."""
        if self.verdict is not None:
            return self.verdict == LEGITIMATE
        return not self.is_anomaly


def build_engine(database_url: str) -> Engine:
    """Create the engine and any missing tables."""
    # Hosting providers hand out postgres:// URLs, which SQLAlchemy does not recognise.
    url = make_url(database_url.replace("postgres://", "postgresql://", 1))
    if url.drivername == "postgresql":
        url = url.set(drivername="postgresql+psycopg")
    if url.get_backend_name() != "sqlite":
        engine = create_engine(url, pool_pre_ping=True)
    else:
        if url.database and url.database != ":memory:":
            Path(url.database).parent.mkdir(parents=True, exist_ok=True)
        engine = create_engine(url, connect_args={"check_same_thread": False, "timeout": 10})

        # WAL lets the API read while the worker and simulator write.
        @event.listens_for(engine, "connect")
        def _configure_sqlite(connection, _record):
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(engine)
    return engine
