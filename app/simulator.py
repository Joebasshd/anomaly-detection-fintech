import logging
import random
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, sessionmaker

from app.database import RawLog, Transaction
from common.parser import TRANSACTION_KEYWORDS

logger = logging.getLogger(__name__)

SOURCE = "simulator"
LOCATIONS = ["Leeds", "London", "Glasgow", "Manchester", "Birmingham", "Cardiff", "Liverpool"]
DEVICES = [
    "Xiaomi Mi 11", "Samsung Galaxy S10", "iPhone 13", "Nokia 3310", "Pixel 6", "Huawei P30",
]
UNFAMILIAR_LOCATIONS = ["Lagos", "Moscow", "Bucharest", "Manila"]
UNFAMILIAR_DEVICES = ["Android Emulator", "Rooted Device", "OnePlus 12"]

MALFORMED_RATE = 0.05
MISSING_FIELD_RATE = 0.12
ANOMALY_RATE = 0.02
BURST_SIZE = 10

AMOUNT_SPIKE = "amount_spike"
VELOCITY_BURST = "velocity_burst"
ACCOUNT_TAKEOVER = "account_takeover"
SCENARIOS = [AMOUNT_SPIKE, VELOCITY_BURST, ACCOUNT_TAKEOVER]


@dataclass
class Event:
    user_id: str
    timestamp: datetime
    txn_type: str
    amount: float
    location: str
    device: str


def _iso(event: Event) -> str:
    return event.timestamp.strftime("%Y-%m-%d %H:%M:%S")


LOG_FORMATS = [
    lambda e, c: f"{_iso(e)}::{e.user_id}::{e.txn_type}::{e.amount}::{e.location}::{e.device}",
    lambda e, c: f"usr:{e.user_id}|{e.txn_type}|{c}{e.amount}|{e.location}|{_iso(e)}|{e.device}",
    lambda e, c: (
        f"{_iso(e)} >> [{e.user_id}] did {e.txn_type} - amt={c}{e.amount} - {e.location}"
        f" // dev:{e.device}"
    ),
    lambda e, c: (
        f"{_iso(e)} | user: {e.user_id} | txn: {e.txn_type} of {c}{e.amount} from {e.location}"
        f" | device: {e.device}"
    ),
    lambda e, c: (
        f"{_iso(e)} - user={e.user_id} - action={e.txn_type} {c}{e.amount} - ATM: {e.location}"
        f" - device={e.device}"
    ),
    lambda e, c: (
        f"{e.timestamp:%d/%m/%Y %H:%M:%S} ::: {e.user_id} *** {e.txn_type.upper()} :::"
        f" amt:{e.amount}{c} @ {e.location} <{e.device}>"
    ),
    lambda e, c: f"{e.user_id} {_iso(e)} {e.txn_type} {e.amount} {e.location} {e.device}",
]


class TransactionSimulator:
    """Writes realistic raw log lines into the database, including planted anomalies.

    Event times come from a virtual clock that advances at the pace of the historical
    data. Wall-clock times would squeeze days of activity into minutes and make every
    user look like a velocity attack.
    """

    def __init__(self, sessions: sessionmaker[Session], rate: float, seed: int | None = None):
        self.rate = rate
        self._sessions = sessions
        self._random = random.Random(seed)
        self._control = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._load_population()

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, rate: float | None = None) -> None:
        """Start sending logs, or restart at a new rate (log lines per second)."""
        with self._control:
            self._halt()
            self.rate = rate or self.rate
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="simulator", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        with self._control:
            self._halt()

    def next_logs(self) -> list[RawLog]:
        """Generate the next arrival: usually one log, or several for a velocity burst."""
        self._clock += timedelta(seconds=self._random.expovariate(1 / self._mean_gap_seconds))
        if self._random.random() < MALFORMED_RATE:
            return [RawLog(raw_text="MALFORMED_LOG", source=SOURCE)]

        event = self._normal_event()
        if self._random.random() >= ANOMALY_RATE:
            return [self._to_log(event)]

        scenario = self._random.choice(SCENARIOS)
        if scenario == VELOCITY_BURST:
            return self._burst(event)
        if scenario == AMOUNT_SPIKE:
            event.amount = round(self._random.uniform(15_000, 60_000), 2)
        else:
            event.location = self._random.choice(UNFAMILIAR_LOCATIONS)
            event.device = self._random.choice(UNFAMILIAR_DEVICES)
        return [self._to_log(event, scenario)]

    def _run(self) -> None:
        while not self._stop.wait(1 / self.rate):
            try:
                with self._sessions.begin() as session:
                    session.add_all(self.next_logs())
            except Exception:
                logger.exception("Simulator could not write a log")

    def _halt(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    def _load_population(self) -> None:
        is_history = Transaction.raw_log_id.is_(None)
        with self._sessions() as session:
            counts = session.execute(
                select(Transaction.user_id, func.count()).where(is_history).group_by(
                    Transaction.user_id
                )
            ).all()
            first, last = session.execute(
                select(func.min(Transaction.timestamp), func.max(Transaction.timestamp)).where(
                    is_history
                )
            ).one()
            # API-submitted logs are ignored: one with a far-future date would drag the clock along.
            self._clock = session.scalar(
                select(func.max(Transaction.timestamp))
                .outerjoin(RawLog)
                .where(or_(is_history, RawLog.source == SOURCE))
            )
        if not counts:
            raise ValueError("The simulator needs historical transactions to imitate")
        self._users = [user_id for user_id, _ in counts]
        self._user_weights = [count for _, count in counts]
        self._mean_gap_seconds = (last - first).total_seconds() / sum(self._user_weights)

    def _normal_event(self) -> Event:
        return Event(
            user_id=self._random.choices(self._users, self._user_weights)[0],
            timestamp=self._clock,
            txn_type=self._random.choice(TRANSACTION_KEYWORDS),
            amount=round(self._random.uniform(1, 5000), 2),
            location=self._maybe_missing(self._random.choice(LOCATIONS)),
            device=self._maybe_missing(self._random.choice(DEVICES)),
        )

    def _burst(self, event: Event) -> list[RawLog]:
        logs = []
        for _ in range(BURST_SIZE):
            logs.append(self._to_log(event, VELOCITY_BURST))
            self._clock += timedelta(seconds=self._random.uniform(5, 60))
            event.timestamp = self._clock
            event.amount = round(self._random.uniform(1, 5000), 2)
        return logs

    def _maybe_missing(self, value: str) -> str:
        return "None" if self._random.random() < MISSING_FIELD_RATE else value

    def _to_log(self, event: Event, scenario: str | None = None) -> RawLog:
        render = self._random.choice(LOG_FORMATS)
        return RawLog(
            raw_text=render(event, self._random.choice("$€£")),
            source=SOURCE,
            simulated_scenario=scenario,
        )
