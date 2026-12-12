import logging
import threading
import time
from collections.abc import Callable

from app.scoring import AnomalyScorer

logger = logging.getLogger(__name__)


class Retrainer:
    """Retrains in the background, one run at a time, with a pause between runs."""

    def __init__(
        self,
        train: Callable[[], AnomalyScorer],
        deploy: Callable[[AnomalyScorer], None],
        cooldown_seconds: float,
    ):
        self._train = train
        self._deploy = deploy
        self._cooldown_seconds = cooldown_seconds
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._finished_at: float | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> float:
        """Start a run and return 0, or return how many seconds to wait before trying again."""
        with self._lock:
            if self.is_running:
                return self._cooldown_seconds
            if self._finished_at is not None:
                remaining = self._finished_at + self._cooldown_seconds - time.monotonic()
                if remaining > 0:
                    return remaining
            self._thread = threading.Thread(target=self._run, name="retrainer", daemon=True)
            self._thread.start()
            return 0

    def join(self) -> None:
        if self._thread is not None:
            self._thread.join()

    def _run(self) -> None:
        try:
            self._deploy(self._train())
        except Exception:
            logger.exception("Retraining failed; the current model stays in use")
        finally:
            self._finished_at = time.monotonic()
