import logging
import threading
from datetime import datetime

from sqlalchemy import delete, func, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from app.database import FAILED, PENDING, PROCESSED, REJECTED, RawLog, Transaction, utc_now
from app.features import HISTORY_LIMIT, MISSING
from app.scoring import AnomalyScorer
from common.currency import to_gbp
from common.parser import parse_record

logger = logging.getLogger(__name__)

REQUIRED_FIELDS = ("timestamp", "user_id", "txn_type", "txn_amount")
BATCH_SIZE = 100
PRUNE_EVERY = 500
MAX_AMOUNT = 1_000_000_000


class PipelineWorker:
    """Continuously turns pending raw logs into scored transactions.

    Run only one worker per database: each score depends on the user's earlier
    transactions having been stored first.
    """

    def __init__(
        self,
        sessions: sessionmaker[Session],
        scorer: AnomalyScorer,
        poll_seconds: float,
        logs_kept: int,
    ):
        self.scorer = scorer
        self._sessions = sessions
        self._logs_kept = logs_kept
        self._poll_seconds = poll_seconds
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="pipeline-worker", daemon=True)

    @property
    def is_running(self) -> bool:
        return self._thread.is_alive()

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()

    def process_pending(self) -> int:
        """Process one batch of pending logs, oldest first, and return how many were handled."""
        with self._sessions() as session:
            log_ids = session.scalars(
                select(RawLog.id)
                .where(RawLog.status == PENDING)
                .order_by(RawLog.id)
                .limit(BATCH_SIZE)
            ).all()
        for handled, log_id in enumerate(log_ids):
            if self._stop.is_set():
                return handled
            self._process(log_id)
        return len(log_ids)

    def prune(self) -> None:
        """Delete all but the newest live logs and their transactions."""
        with self._sessions.begin() as session:
            newest = session.scalar(select(func.max(RawLog.id))) or 0
            expired = select(RawLog.id).where(
                RawLog.id <= newest - self._logs_kept, RawLog.status != PENDING
            )
            for statement in (
                delete(Transaction).where(Transaction.raw_log_id.in_(expired)),
                delete(RawLog).where(RawLog.id.in_(expired)),
            ):
                session.execute(statement, execution_options={"synchronize_session": False})

    def _run(self) -> None:
        handled_since_prune = PRUNE_EVERY
        while not self._stop.is_set():
            try:
                if handled_since_prune >= PRUNE_EVERY:
                    self.prune()
                    handled_since_prune = 0
                handled = self.process_pending()
                handled_since_prune += handled
            except Exception:
                logger.exception("Pipeline batch interrupted; pending logs will be retried")
                handled = 0
            if handled == 0:
                self._stop.wait(self._poll_seconds)

    def _process(self, log_id: int) -> None:
        try:
            with self._sessions.begin() as session:
                raw_log = session.get_one(RawLog, log_id)
                self._parse_and_score(session, raw_log)
                raw_log.processed_at = utc_now()
        except OperationalError:
            # The database is busy or unreachable, so the log itself is fine: leave it pending.
            raise
        except Exception as error:
            logger.exception("Could not process raw log %d", log_id)
            with self._sessions.begin() as session:
                raw_log = session.get_one(RawLog, log_id)
                raw_log.status = FAILED
                raw_log.error = f"{type(error).__name__}: {error}"
                raw_log.processed_at = utc_now()

    def _parse_and_score(self, session: Session, raw_log: RawLog) -> None:
        record = parse_record(raw_log.raw_text)
        missing = [name for name in REQUIRED_FIELDS if not record[name]]
        if missing:
            raw_log.status = REJECTED
            raw_log.error = f"Could not read: {', '.join(missing)}"
            return
        if record["txn_amount"] > MAX_AMOUNT:
            raw_log.status = REJECTED
            raw_log.error = f"Amount is above the limit of {MAX_AMOUNT:,}"
            return

        txn = Transaction(
            raw_log_id=raw_log.id,
            user_id=record["user_id"],
            timestamp=datetime.fromisoformat(record["timestamp"]),
            txn_type=record["txn_type"],
            txn_amount=record["txn_amount"],
            currency=record["currency"],
            amount_gbp=to_gbp(record["txn_amount"], record["currency"]),
            location=record["location"] or MISSING,
            device=record["device"] or MISSING,
        )
        history = session.scalars(
            select(Transaction)
            .where(Transaction.user_id == txn.user_id, Transaction.timestamp <= txn.timestamp)
            .order_by(Transaction.timestamp.desc(), Transaction.id.desc())
            .limit(HISTORY_LIMIT)
        ).all()

        score = self.scorer.score(txn, history)
        txn.anomaly_score = score.anomaly_score
        txn.is_anomaly = score.is_anomaly
        txn.detected_by = score.detected_by
        txn.explanation = score.explanation
        session.add(txn)
        raw_log.status = PROCESSED
        if score.is_anomaly:
            logger.warning("ANOMALY %s: %s", txn.user_id, score.explanation)
