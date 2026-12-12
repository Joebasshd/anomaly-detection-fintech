import logging
from collections import defaultdict, deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import shap
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction import DictVectorizer

from app.features import HISTORY_LIMIT, MIN_HISTORY, TransactionLike, compute_features

logger = logging.getLogger(__name__)

MAX_REASONS = 3

# Isolation Forests cannot extrapolate: a value far outside the training range scores no
# worse than the largest one seen, so extreme amounts and bursts need explicit limits.
AMOUNT_ZSCORE_LIMIT = 4
AMOUNT_RATIO_LIMIT = 2
HOURLY_COUNT_LIMIT = 5


@dataclass(frozen=True)
class Score:
    anomaly_score: float
    is_anomaly: bool
    detected_by: str | None
    explanation: str | None


def _describe(feature: str, txn: TransactionLike, features: dict) -> str:
    descriptions = {
        "txn_amount": f"the amount was {txn.txn_amount:,.2f}",
        "amount_zscore": (
            f"the amount is {abs(features['amount_zscore']):.1f} standard deviations "
            f"{'above' if features['amount_zscore'] >= 0 else 'below'} this user's average"
        ),
        "amount_to_avg_ratio": (
            f"the amount is {features['amount_to_avg_ratio']:.1f}x this user's average"
        ),
        "txn_count_1hr": f"the user made {features['txn_count_1hr']} transaction(s) within an hour",
        "txn_count_24hr": (
            f"the user made {features['txn_count_24hr']} transaction(s) within 24 hours"
        ),
        "is_new_location": (
            f"the user has {'never' if features['is_new_location'] else 'previously'} "
            f"transacted in {txn.location}"
        ),
        "is_new_device": (
            f"the user has {'never' if features['is_new_device'] else 'previously'} "
            f"used {txn.device}"
        ),
        "hour_of_day": f"it happened at {txn.timestamp:%H:%M}",
        "is_weekend": f"it happened on a {txn.timestamp:%A}",
        "txn_type": f"it was a {txn.txn_type}",
    }
    return descriptions[feature]


def _broken_rules(features: dict) -> list[str]:
    broken = []
    if (
        features["amount_zscore"] >= AMOUNT_ZSCORE_LIMIT
        and features["amount_to_avg_ratio"] >= AMOUNT_RATIO_LIMIT
    ):
        broken.append("amount_zscore")
    if features["txn_count_1hr"] >= HOURLY_COUNT_LIMIT:
        broken.append("txn_count_1hr")
    return broken


def _source_feature(column: str) -> str:
    if column.startswith("hour_of_day"):
        return "hour_of_day"
    return column.split("=")[0]


class AnomalyScorer:
    """Scores single transactions and explains the ones it flags."""

    def __init__(self, vectorizer: DictVectorizer, forest: IsolationForest):
        self._vectorizer = vectorizer
        self._forest = forest
        self._explainer = shap.TreeExplainer(forest)
        self._columns = vectorizer.get_feature_names_out()

    @classmethod
    def train(cls, transactions: Iterable[TransactionLike]) -> "AnomalyScorer":
        """Replay transactions in time order and fit on the features each would have had live."""
        history_by_user = defaultdict(lambda: deque(maxlen=HISTORY_LIMIT))
        rows = []
        for txn in sorted(transactions, key=lambda t: t.timestamp):
            history = history_by_user[txn.user_id]
            if len(history) >= MIN_HISTORY:
                rows.append(compute_features(txn, history))
            history.append(txn)
        if not rows:
            raise ValueError(f"Training needs users with more than {MIN_HISTORY} transactions")

        vectorizer = DictVectorizer(sparse=False)
        forest = IsolationForest(
            n_estimators=100, max_samples=128, contamination=0.01, random_state=42
        )
        forest.fit(vectorizer.fit_transform(rows))
        logger.info("Trained on %d transactions", len(rows))
        return cls(vectorizer, forest)

    @classmethod
    def load(cls, path: Path) -> "AnomalyScorer":
        artifact = joblib.load(path)
        return cls(artifact["vectorizer"], artifact["forest"])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"vectorizer": self._vectorizer, "forest": self._forest}, path)

    def score(self, txn: TransactionLike, history: Sequence[TransactionLike]) -> Score:
        """Score a transaction with the model and the rules; either one can flag it.

        A negative anomaly_score means the model finds it anomalous, and lower is more so.
        """
        features = compute_features(txn, history)
        vector = self._vectorizer.transform([features])
        anomaly_score = float(self._forest.decision_function(vector)[0])
        reasons = _broken_rules(features)
        detectors = ["rules"] if reasons else []
        if anomaly_score < 0:
            detectors.append("model")
            reasons += [name for name in self._model_reasons(vector) if name not in reasons]
        if not detectors:
            return Score(anomaly_score, False, None, None)

        described = "; ".join(_describe(name, txn, features) for name in reasons[:MAX_REASONS])
        return Score(anomaly_score, True, "+".join(detectors), f"Flagged because {described}.")

    def _model_reasons(self, vector: np.ndarray) -> list[str]:
        contributions: dict[str, float] = defaultdict(float)
        for column, value in zip(self._columns, self._explainer.shap_values(vector)[0]):
            contributions[_source_feature(column)] += float(value)

        # Negative SHAP values shorten the isolation path, which is what makes a point anomalous.
        return sorted(
            (name for name, value in contributions.items() if value < 0), key=contributions.get
        )
