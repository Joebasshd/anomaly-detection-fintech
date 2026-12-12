import logging
from pathlib import Path

import pandas as pd
from sqlalchemy import insert, select
from sqlalchemy.orm import Session, sessionmaker

from app.database import Transaction
from app.scoring import AnomalyScorer
from parser import load_and_parse_logs

logger = logging.getLogger(__name__)


def load_history(sessions: sessionmaker[Session], csv_path: Path) -> None:
    """Fill an empty database with the historical CSV so users start with a baseline."""
    with sessions.begin() as session:
        if session.scalar(select(Transaction.id).limit(1)) is not None:
            return
        history = load_and_parse_logs(str(csv_path)).dropna()
        history["timestamp"] = pd.to_datetime(history["timestamp"])
        session.execute(insert(Transaction), history.to_dict("records"))
        logger.info("Loaded %d historical transactions", len(history))


def load_or_train_scorer(sessions: sessionmaker[Session], model_path: Path) -> AnomalyScorer:
    """Reuse the saved model, or train one on the historical transactions."""
    if model_path.exists():
        return AnomalyScorer.load(model_path)
    with sessions() as session:
        history = session.scalars(select(Transaction).where(Transaction.raw_log_id.is_(None)))
        scorer = AnomalyScorer.train(history)
    scorer.save(model_path)
    return scorer
