from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class LogIn(BaseModel):
    raw_log: str = Field(
        min_length=1,
        max_length=500,
        # PostgreSQL text columns cannot store NUL characters.
        pattern=r"^[^\x00]*$",
        examples=["2025-08-01 12:00:00::user1001::withdrawal::48000.00::Leeds::Pixel 6"],
    )


class ReviewIn(BaseModel):
    verdict: Literal["fraud", "legitimate"] | None = Field(description="null removes the verdict")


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
    currency: str
    amount_gbp: float
    location: str
    device: str
    anomaly_score: float | None
    is_anomaly: bool | None
    detected_by: str | None
    explanation: str | None
    verdict: str | None


class LogDetail(LogOut):
    transaction: TransactionOut | None


class FeedTransaction(TransactionOut):
    raw_text: str


class SimulatorStatus(BaseModel):
    running: bool
    logs_per_second: float


class ModelStatus(BaseModel):
    trained_at: datetime
    trained_on: int
    retraining: bool


class ScenarioResult(BaseModel):
    planted: int
    caught: int


class Stats(BaseModel):
    """Figures covering the live logs currently kept, not all time."""

    logs_by_status: dict[str, int]
    transactions_scored: int
    anomalies_flagged: int
    anomalies_by_detector: dict[str, int]
    average_latency_ms: float | None
    planted_anomalies: dict[str, ScenarioResult]
    false_alarms: int = Field(description="Simulated normal transactions that were flagged")
    reviews: dict[str, int]


class Feed(BaseModel):
    """Everything the dashboard shows, fetched in one request."""

    stats: Stats
    simulator: SimulatorStatus
    model: ModelStatus
    transactions: list[FeedTransaction]
    alerts: list[FeedTransaction]
