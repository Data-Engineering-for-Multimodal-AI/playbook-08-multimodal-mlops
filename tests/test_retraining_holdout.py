import numpy as np
import pandas as pd

from src.models import train


class _PredictFromFirstFeature:
    def predict(self, X):
        return X[:, 0]

    def predict_proba(self, X):
        return np.column_stack([1 - X[:, 0], X[:, 0]])


def test_retraining_test_metrics_exclude_seen_windows_by_timestamp():
    X = np.array([[1], [0], [0], [0]])
    y = np.array([1, 1, 0, 0])
    timestamps = pd.Series([100, 200, 300, 400])
    recent = pd.DataFrame({"timestamp": [10, 100, 100]})
    metrics, count = train._heldout_test_metrics(
        _PredictFromFirstFeature(), X, y, timestamps, recent
    )
    assert count == 3
    assert metrics["f1"] == 0.0
    assert train.classification_metrics(_PredictFromFirstFeature(), X, y)["f1"] > 0.0


def test_retraining_does_not_report_a_holdout_when_membership_is_unknown_or_empty():
    model = _PredictFromFirstFeature()
    X, y, timestamps = np.array([[1]]), np.array([1]), pd.Series([100])
    for recent in (pd.DataFrame({"timestamp": [100]}), pd.DataFrame(index=[0])):
        assert train._heldout_test_metrics(model, X, y, timestamps, recent) == ({}, 0)


def test_retraining_logs_separate_held_out_and_inclusive_f1(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    class StubModel(_PredictFromFirstFeature):
        feature_importances_ = np.array([1.0])

        def fit(self, X, y, sample_weight):
            return self

        def predict_proba(self, X):
            return np.column_stack([1 - X[:, 0], X[:, 0]])

    features = tmp_path / "features.parquet"
    labels = tmp_path / "labels.parquet"
    timestamps = [0, 100, 200, 300, 400, 500, 600, 700]
    pd.DataFrame(
        {"timestamp": timestamps, "features": [[0], [1], [0], [1], [1], [0], [0], [0]]}
    ).to_parquet(features)
    pd.DataFrame(
        {"timestamp": timestamps, "label": [0, 1, 0, 1, 1, 1, 0, 0]}
    ).to_parquet(labels)
    recent = {
        "X": np.array([[1]]),
        "y": np.array([1]),
        "monitor": pd.DataFrame({"timestamp": [400]}),
    }
    logged = {}
    monkeypatch.setattr(train, "make_model", lambda *args: StubModel())
    monkeypatch.setattr(train.pickle, "dump", lambda *args: None)
    monkeypatch.setattr(train, "champion_version", lambda client: 1)
    monkeypatch.setattr(train, "save_reference_stats", lambda *args: "")
    monkeypatch.setattr(
        train,
        "setup_mlflow",
        lambda: SimpleNamespace(set_model_version_tag=lambda *args: None),
    )
    monkeypatch.setattr(
        train,
        "mlflow",
        SimpleNamespace(
            set_experiment=lambda *args: None,
            start_run=lambda **kwargs: nullcontext(
                SimpleNamespace(info=SimpleNamespace(run_id="fixture"))
            ),
            log_params=lambda *args: None,
            log_metrics=logged.update,
            log_artifact=lambda *args: None,
            xgboost=SimpleNamespace(
                log_model=lambda *args, **kwargs: SimpleNamespace(
                    registered_model_version="2"
                )
            ),
        ),
    )
    params = {
        "model.params": {},
        "model.type": "xgboost",
        "pipeline.test_size": 0.5,
        "pipeline.validation_size": 0.25,
    }
    monkeypatch.setattr(
        train, "get_param", lambda key, default=None: params.get(key, default)
    )

    result = train.train_model(
        str(features), str(labels), str(tmp_path), "fixture", recent
    )

    assert logged["test_f1"] == 0.0
    assert logged["test_f1_including_recent"] == 2 / 3
    assert result["test_size"] == 3
