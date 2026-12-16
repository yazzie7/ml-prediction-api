import json

import joblib
import numpy as np
import pytest
import sklearn.base

from ml_api.data import train_test_data
from ml_api.model_store import (
    ModelLoadError,
    ModelMetadata,
    file_sha256,
    load_metadata,
    load_model,
    metadata_path,
    save_metadata,
    save_model,
)
from ml_api.train import build_pipeline


@pytest.fixture
def split(housing_frame):
    return train_test_data(housing_frame)


@pytest.fixture
def pipeline(split):
    return build_pipeline().fit(split.X_train, split.y_train)


def test_loaded_model_gives_identical_predictions(tmp_path, pipeline, split):
    path = tmp_path / "model.joblib"

    save_model(pipeline, path)

    np.testing.assert_array_equal(
        load_model(path).predict(split.X_test), pipeline.predict(split.X_test)
    )


def test_save_creates_parent_directories(tmp_path, pipeline):
    path = tmp_path / "new" / "dir" / "model.joblib"

    save_model(pipeline, path)

    assert path.is_file()


def test_failed_save_keeps_previous_model(monkeypatch, tmp_path, pipeline):
    path = tmp_path / "model.joblib"
    save_model(pipeline, path)
    original = path.read_bytes()

    def crash_midway(obj, filename):
        filename.write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(joblib, "dump", crash_midway)
    with pytest.raises(OSError, match="disk full"):
        save_model(pipeline, path)

    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]  # no temporary files left behind


def test_missing_file_says_how_to_train(tmp_path):
    with pytest.raises(ModelLoadError, match="python -m ml_api.train"):
        load_model(tmp_path / "model.joblib")


def test_other_sklearn_version_is_rejected(monkeypatch, tmp_path, pipeline):
    path = tmp_path / "model.joblib"
    with monkeypatch.context() as patch:
        # scikit-learn stamps this version into every estimator it pickles.
        patch.setattr(sklearn.base, "__version__", "0.0.1")
        save_model(pipeline, path)

    with pytest.raises(ModelLoadError, match="0.0.1"):
        load_model(path)


@pytest.mark.parametrize("content", [b"", b"not a joblib file"])
def test_unreadable_file_is_a_model_load_error(tmp_path, content):
    path = tmp_path / "model.joblib"
    path.write_bytes(content)

    with pytest.raises(ModelLoadError, match="Could not read"):
        load_model(path)


def test_file_without_a_pipeline_is_rejected(tmp_path):
    path = tmp_path / "model.joblib"
    joblib.dump({"not": "a model"}, path)

    with pytest.raises(ModelLoadError, match="dict, not a scikit-learn Pipeline"):
        load_model(path)


# --- Metadata ---------------------------------------------------------------


@pytest.fixture
def saved_model(tmp_path, pipeline):
    path = tmp_path / "model.joblib"
    save_model(pipeline, path)
    return path


def make_metadata(model_sha256: str) -> ModelMetadata:
    return ModelMetadata(
        trained_at="2026-12-16T18:49:00+00:00",
        package_version="0.1.0",
        sklearn_version="1.9.1",
        feature_columns=["MedInc", "HouseAge"],
        n_train_rows=80,
        n_test_rows=20,
        metrics={"mae": 0.3, "rmse": 0.45, "r2": 0.8},
        baseline_metrics={"mae": 0.9, "rmse": 1.1, "r2": 0.0},
        model_sha256=model_sha256,
    )


def test_metadata_sits_next_to_the_model(tmp_path):
    assert metadata_path(tmp_path / "model.joblib") == tmp_path / "model.json"


def test_metadata_round_trips(saved_model):
    metadata = make_metadata(file_sha256(saved_model))

    written = save_metadata(metadata, saved_model)

    assert written == metadata_path(saved_model)
    assert load_metadata(saved_model) == metadata


def test_metadata_file_is_readable_json(saved_model):
    save_metadata(make_metadata(file_sha256(saved_model)), saved_model)

    # Plain JSON: inspectable with any tool, no unpickling needed.
    content = json.loads(metadata_path(saved_model).read_text(encoding="utf-8"))
    assert content["metrics"]["rmse"] == 0.45


def test_file_sha256_changes_with_content(tmp_path):
    path = tmp_path / "file.bin"
    path.write_bytes(b"one")
    first = file_sha256(path)
    path.write_bytes(b"two")

    assert file_sha256(path) != first
    assert len(first) == 64


def test_missing_metadata_is_a_model_load_error(saved_model):
    with pytest.raises(ModelLoadError, match="No metadata"):
        load_metadata(saved_model)


@pytest.mark.parametrize(
    "content",
    ["not json", "[1, 2]", '{"trained_at": "2026-12-16"}'],
    ids=["not-json", "not-an-object", "missing-keys"],
)
def test_malformed_metadata_is_a_model_load_error(saved_model, content):
    metadata_path(saved_model).write_text(content, encoding="utf-8")

    with pytest.raises(ModelLoadError, match="Could not read the metadata"):
        load_metadata(saved_model)


def test_metadata_for_another_model_is_rejected(saved_model):
    save_metadata(make_metadata("0" * 64), saved_model)

    with pytest.raises(ModelLoadError, match="different model"):
        load_metadata(saved_model)
