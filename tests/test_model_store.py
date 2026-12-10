import joblib
import numpy as np
import pytest
import sklearn.base

from ml_api.data import train_test_data
from ml_api.model_store import ModelLoadError, load_model, save_model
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
