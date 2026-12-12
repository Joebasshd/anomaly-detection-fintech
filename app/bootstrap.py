import logging
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd
from sqlalchemy import insert, select
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings
from app.database import Transaction, build_engine
from app.scoring import AnomalyScorer
from common.currency import to_gbp
from common.parser import load_and_parse_logs

logger = logging.getLogger(__name__)

LIVE_TRAINING_LIMIT = 10_000


@dataclass(slots=True)
class TrainingTransaction:
    """A plain copy of a Transaction. Training reads millions of attributes, and ORM objects
    make each of those reads several times slower."""

    user_id: str
    timestamp: datetime
    txn_type: str
    amount_gbp: float
    location: str
    device: str
    is_trusted: bool

    @classmethod
    def copy_of(cls, txn: Transaction) -> "TrainingTransaction":
        return cls(
            txn.user_id,
            txn.timestamp,
            txn.txn_type,
            txn.amount_gbp,
            txn.location,
            txn.device,
            txn.is_trusted,
        )


def load_history(sessions: sessionmaker[Session], csv_path: Path) -> None:
    """Fill an empty database with the historical CSV so users start with a baseline."""
    with sessions.begin() as session:
        if session.scalar(select(Transaction.id).limit(1)) is not None:
            return
        history = load_and_parse_logs(str(csv_path)).dropna()
        history["timestamp"] = pd.to_datetime(history["timestamp"])
        history["amount_gbp"] = [
            to_gbp(amount, currency)
            for amount, currency in zip(history["txn_amount"], history["currency"])
        ]
        session.execute(insert(Transaction), history.to_dict("records"))
        logger.info("Loaded %d historical transactions", len(history))


def train_scorer(sessions: sessionmaker[Session], model_path: Path) -> AnomalyScorer:
    """Train on the history plus recent live transactions, honouring reviewers' verdicts."""
    with sessions() as session:
        history = session.scalars(
            select(Transaction).where(Transaction.raw_log_id.is_(None))
        ).all()
        live = session.scalars(
            select(Transaction)
            .where(Transaction.raw_log_id.is_not(None))
            .order_by(Transaction.id.desc())
            .limit(LIVE_TRAINING_LIMIT)
        ).all()
        transactions = [TrainingTransaction.copy_of(txn) for txn in (*history, *live)]
    scorer = AnomalyScorer.train(transactions)
    scorer.save(model_path)
    return scorer


def train_in_separate_process(database_url: str, model_path: Path) -> AnomalyScorer:
    """Train without slowing down live scoring, which would otherwise compete for the GIL."""
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=spawn) as executor:
        executor.submit(_train_and_save, database_url, model_path).result()
    return AnomalyScorer.load(model_path)


def _train_and_save(database_url: str, model_path: Path) -> None:
    train_scorer(sessionmaker(build_engine(database_url)), model_path)


def load_or_train_scorer(sessions: sessionmaker[Session], model_path: Path) -> AnomalyScorer:
    """Reuse the saved model if there is one."""
    if model_path.exists():
        return AnomalyScorer.load(model_path)
    return train_scorer(sessions, model_path)


def main() -> None:
    """Prepare the database and model ahead of time, so that the server starts quickly."""
    settings = Settings()
    engine = build_engine(settings.database_url)
    sessions = sessionmaker(engine)
    load_history(sessions, settings.history_csv)
    load_or_train_scorer(sessions, settings.model_path)
    engine.dispose()


if __name__ == "__main__":
    main()
