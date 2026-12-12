import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _env_flag(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Runtime configuration, overridable through environment variables."""

    database_url: str = field(
        default_factory=lambda: os.getenv(
            "DATABASE_URL", f"sqlite:///{(PROJECT_ROOT / 'data' / 'transactions.db').as_posix()}"
        )
    )
    model_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("MODEL_PATH", PROJECT_ROOT / "data" / "realtime_model.joblib")
        )
    )
    history_csv: Path = field(
        default_factory=lambda: Path(
            os.getenv("HISTORY_CSV", PROJECT_ROOT / "datasets" / "synthetic_dirty_transaction_logs.csv")
        )
    )
    simulator_autostart: bool = field(
        default_factory=lambda: _env_flag("SIMULATOR_AUTOSTART", True)
    )
    simulator_rate: float = field(
        default_factory=lambda: float(os.getenv("SIMULATOR_RATE", "2"))
    )
    allow_simulator_control: bool = field(
        default_factory=lambda: _env_flag("ALLOW_SIMULATOR_CONTROL", True)
    )
    max_pending_logs: int = field(
        default_factory=lambda: int(os.getenv("MAX_PENDING_LOGS", "1000"))
    )
    live_logs_kept: int = field(
        default_factory=lambda: int(os.getenv("LIVE_LOGS_KEPT", "20000"))
    )
    snapshot_seconds: float = 1.5
    retrain_cooldown_seconds: float = 60
    worker_poll_seconds: float = 0.2
