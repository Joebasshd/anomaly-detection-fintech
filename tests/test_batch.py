import numpy as np
import pandas as pd
import pytest
import shap

from app.config import Settings
from batch import features, main, model


@pytest.fixture
def in_tmp_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(model, "MODEL_PATH", tmp_path / "model.pkl")


def test_each_explanation_uses_its_own_transactions_shap_values(in_tmp_dir, monkeypatch):
    explained = []

    def capture(instance, shap_vals, **_):
        explained.append((instance, shap_vals))
        return "explanation"

    models = []
    tree_explainer = shap.TreeExplainer
    monkeypatch.setattr(
        shap, "TreeExplainer", lambda model: models.append(model) or tree_explainer(model)
    )
    monkeypatch.setattr(main, "explain_anomaly_naturally", capture)
    result = main.process_file(str(Settings().history_csv), output_path="out.csv")

    assert len(explained) == len(result) > 0
    instances = pd.DataFrame([instance for instance, _ in explained])
    expected = tree_explainer(models[0]).shap_values(instances)
    np.testing.assert_allclose([values for _, values in explained], expected, atol=1e-6)


def test_24_hour_count_belongs_to_the_right_transaction():
    rows = pd.DataFrame(
        {
            "user_id": ["b", "a", "b", "a", "a"],
            "timestamp": pd.to_datetime(
                [
                    "2025-01-01 10:00",
                    "2025-01-09 10:00",
                    "2025-01-01 11:00",
                    "2025-01-01 10:00",
                    "2025-01-05 10:00",
                ]
            ),
            "location": ["Leeds"] * 5,
        }
    )
    features.add_transaction_frequency_features(rows)
    assert rows["txn_count_24hr"].sort_index().tolist() == [1, 1, 2, 1, 1]
