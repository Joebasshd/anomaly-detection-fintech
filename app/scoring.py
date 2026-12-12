import logging
from collections import defaultdict, deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import shap
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction import DictVectorizer

from app.database import utc_now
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


def _transactions(count: int) -> str:
    return f"{count} transaction{'' if count == 1 else 's'}"


def _describe(feature: str, txn: TransactionLike, features: dict) -> str:
    descriptions = {
        "amount_gbp": f"the amount was £{txn.amount_gbp:,.2f}",
        "amount_zscore": (
            f"the amount is {abs(features['amount_zscore']):.1f} standard deviations "
            f"{'above' if features['amount_zscore'] >= 0 else 'below'} this user's average"
        ),
        "amount_to_avg_ratio": (
            f"the amount is {features['amount_to_avg_ratio']:.1f}x this user's average"
        ),
        "txn_count_1hr": f"the user made {_transactions(features['txn_count_1hr'])} within an hour",
        "txn_count_24hr": (
            f"the user made {_transactions(features['txn_count_24hr'])} within 24 hours"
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


def _average_path_length(sample_count: np.ndarray) -> np.ndarray:
    """Expected depth needed to isolate one point among this many (Liu et al., 2008)."""
    count = np.asarray(sample_count, dtype=float)
    above_two = np.maximum(count, 3)
    length = 2 * (np.log(above_two - 1) + np.euler_gamma) - 2 * (above_two - 1) / above_two
    return np.where(count <= 1, 0, np.where(count == 2, 1, length))


def _isolation_depths(tree) -> np.ndarray:
    """Path length that each node of a fitted tree gives to the points landing in it."""
    depth = np.zeros(tree.node_count)
    for node in range(tree.node_count):
        left, right = tree.children_left[node], tree.children_right[node]
        if left != right:
            depth[left] = depth[right] = depth[node] + 1
    return depth + _average_path_length(tree.n_node_samples)


class FastForest:
    """IsolationForest.decision_function for single rows, without its per-tree overhead.

    scikit-learn wraps every tree in a joblib task, costing about 20 ms per row. Calling the
    trees one by one is faster but releases the GIL each time, which stalls scoring whenever
    another thread is busy. Here all trees sit in shared arrays and are walked together.
    """

    def __init__(self, forest: IsolationForest):
        trees = [estimator.tree_ for estimator in forest.estimators_]
        sizes = [tree.node_count for tree in trees]
        self._roots = np.cumsum([0, *sizes[:-1]])
        offsets = np.repeat(self._roots, sizes)
        nodes = np.arange(sum(sizes))
        left = np.concatenate([tree.children_left for tree in trees])
        right = np.concatenate([tree.children_right for tree in trees])
        is_leaf = left == right

        # Leaves lead to themselves, so shallow trees wait while deeper ones finish.
        self._left = np.where(is_leaf, nodes, left + offsets)
        self._right = np.where(is_leaf, nodes, right + offsets)
        self._feature = np.where(is_leaf, 0, np.concatenate([tree.feature for tree in trees]))
        self._threshold = np.concatenate([tree.threshold for tree in trees])
        self._isolation_depth = np.concatenate([_isolation_depths(tree) for tree in trees])
        self._max_depth = max(tree.max_depth for tree in trees)
        self._scale = len(trees) * float(_average_path_length(forest.max_samples_))
        self._offset = forest.offset_

    def decision_function(self, row: np.ndarray) -> float:
        """Return the same value as scikit-learn for one row of features."""
        row = row.astype(np.float32)
        node = self._roots
        for _ in range(self._max_depth):
            goes_left = row[self._feature[node]] <= self._threshold[node]
            node = np.where(goes_left, self._left[node], self._right[node])
        total_depth = self._isolation_depth[node].sum()
        return float(-(2 ** (-total_depth / self._scale)) - self._offset)


class AnomalyScorer:
    """Scores single transactions and explains the ones it flags."""

    def __init__(
        self,
        vectorizer: DictVectorizer,
        forest: IsolationForest,
        trained_at: datetime,
        trained_on: int,
        explainer: shap.TreeExplainer | None = None,
    ):
        self.trained_at = trained_at
        self.trained_on = trained_on
        self._vectorizer = vectorizer
        self._forest = forest
        self._fast_forest = FastForest(forest)
        self._explainer = explainer or shap.TreeExplainer(forest)
        self._columns = vectorizer.get_feature_names_out()

    @classmethod
    def train(cls, transactions: Iterable[TransactionLike]) -> "AnomalyScorer":
        """Replay transactions in time order and fit on the features each would have had live."""
        history_by_user = defaultdict(lambda: deque(maxlen=HISTORY_LIMIT))
        rows = []
        for txn in sorted(transactions, key=lambda t: t.timestamp):
            history = history_by_user[txn.user_id]
            if txn.is_trusted and len(history) >= MIN_HISTORY:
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
        return cls(vectorizer, forest, utc_now(), len(rows))

    @classmethod
    def load(cls, path: Path) -> "AnomalyScorer":
        return cls(**joblib.load(path))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        artifact = {
            "vectorizer": self._vectorizer,
            "forest": self._forest,
            "trained_at": self.trained_at,
            "trained_on": self.trained_on,
            "explainer": self._explainer,
        }
        joblib.dump(artifact, path)

    def score(self, txn: TransactionLike, history: Sequence[TransactionLike]) -> Score:
        """Score a transaction with the model and the rules; either one can flag it.

        A negative anomaly_score means the model finds it anomalous, and lower is more so.
        """
        features = compute_features(txn, history)
        vector = self._vectorizer.transform([features])
        anomaly_score = self._fast_forest.decision_function(vector[0])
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
