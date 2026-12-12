import numpy as np
import pytest
from sklearn.ensemble import IsolationForest

from app.scoring import FastForest


@pytest.mark.parametrize("max_samples", [2, 3, 128])
def test_fast_forest_matches_scikit_learn(max_samples):
    random = np.random.default_rng(0)
    training = random.normal(size=(500, 5)).round(1)
    forest = IsolationForest(max_samples=max_samples, contamination=0.01, random_state=1)
    forest.fit(training)
    fast = FastForest(forest)
    rows = random.normal(scale=3, size=(50, 5))
    np.testing.assert_allclose(
        [fast.decision_function(row) for row in rows],
        forest.decision_function(rows),
        atol=1e-9,
    )
