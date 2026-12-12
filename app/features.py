"""Features for one transaction, using only what was known when it happened."""

import math
from collections.abc import Sequence
from datetime import datetime, timedelta
from statistics import fmean, stdev
from typing import Protocol

HISTORY_LIMIT = 200
MIN_HISTORY = 10
MISSING = "No data"


class TransactionLike(Protocol):
    user_id: str
    timestamp: datetime
    txn_type: str
    txn_amount: float
    location: str
    device: str
    is_anomaly: bool | None


def _is_unseen(value: str, seen: set[str]) -> int:
    return int(value != MISSING and value not in seen)


def compute_features(
    txn: TransactionLike, history: Sequence[TransactionLike]
) -> dict[str, float | str]:
    """Describe a transaction relative to the same user's earlier ones.

    Training and live scoring both call this, so a feature always means the same thing.
    """
    hour_angle = 2 * math.pi * txn.timestamp.hour / 24
    features: dict[str, float | str] = {
        "txn_amount": txn.txn_amount,
        "amount_zscore": 0.0,
        "amount_to_avg_ratio": 1.0,
        "is_new_location": 0,
        "is_new_device": 0,
        "hour_of_day_sin": math.sin(hour_angle),
        "hour_of_day_cos": math.cos(hour_angle),
        "is_weekend": int(txn.timestamp.weekday() >= 5),
        "txn_type": txn.txn_type,
    }

    def count_since(window: timedelta) -> int:
        return 1 + sum(past.timestamp > txn.timestamp - window for past in history)

    features["txn_count_1hr"] = count_since(timedelta(hours=1))
    features["txn_count_24hr"] = count_since(timedelta(hours=24))

    # Flagged transactions still count towards velocity, but letting them into the
    # baseline would teach the system that a fraudster's behaviour is normal.
    trusted = [past for past in history if not past.is_anomaly]
    if len(trusted) < MIN_HISTORY:
        return features

    amounts = [past.txn_amount for past in trusted]
    average = fmean(amounts)
    # The floor stops users with near-identical amounts producing huge z-scores.
    spread = max(stdev(amounts), 0.05 * average, 0.01)
    features["amount_zscore"] = (txn.txn_amount - average) / spread
    features["amount_to_avg_ratio"] = txn.txn_amount / max(average, 0.01)
    features["is_new_location"] = _is_unseen(txn.location, {past.location for past in trusted})
    features["is_new_device"] = _is_unseen(txn.device, {past.device for past in trusted})
    return features
