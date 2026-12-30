"""Save the trained pipeline to disk and load it back.

joblib files are pickles, and loading a pickle can run arbitrary code. Only
load model files you produced yourself.

Next to each model, training writes a small JSON file of metadata (when it was
trained, with which library versions, on how many rows, and how it scored).
It is plain JSON rather than part of the pickle so it can be read, diffed and
served without unpickling anything.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import warnings
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.pipeline import Pipeline

from ml_api.data import FEATURE_COLUMNS

#: Default artifact location, relative to the directory the command runs in.
DEFAULT_MODEL_PATH = Path("models/model.joblib")


class ModelLoadError(RuntimeError):
    """The model file is missing or cannot be used by this environment."""


@dataclass(frozen=True)
class ModelMetadata:
    """Facts about one trained model, stored next to it as JSON.

    Metrics are test-set scores in the target's units ($100,000), keyed by
    name (``mae``, ``rmse``, ``r2``). ``model_sha256`` is the hash of the
    model file the metadata describes, so a model and metadata from two
    different training runs are detected rather than silently paired.

    ``cross_validation`` summarizes the fold scores on the training set
    (``rmse_mean``, ``rmse_std``, ``n_folds``). It was added after the first
    models were saved, so it is optional: ``None`` means "not recorded".
    ``feature_importance`` is optional for the same reason: a list of
    ``{"feature": ..., "rmse_increase": ...}`` objects, most important first,
    measured on the test set by permutation.
    ``feature_ranges`` maps each input column to the ``min`` and ``max`` it
    took in the training rows; also optional, for the same reason.
    """

    trained_at: str
    package_version: str
    sklearn_version: str
    feature_columns: list[str]
    n_train_rows: int
    n_test_rows: int
    metrics: dict[str, float]
    baseline_metrics: dict[str, float]
    model_sha256: str
    cross_validation: dict[str, float] | None = None
    feature_importance: list[dict[str, str | float]] | None = None
    feature_ranges: dict[str, dict[str, float]] | None = None


def _write_atomically(path: Path, write: Callable[[Path], object]) -> None:
    """Call ``write`` on a temporary file, then rename it to ``path``.

    A crash part-way through never leaves a half-written file at ``path``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    # Same directory as the target: a rename is only atomic within a filesystem.
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp_dir:
        tmp_path = Path(tmp_dir) / path.name
        write(tmp_path)
        os.replace(tmp_path, path)


def save_model(pipeline: Pipeline, path: Path = DEFAULT_MODEL_PATH) -> None:
    """Write ``pipeline`` to ``path``, creating parent directories if needed.

    The file is written under a temporary name and then renamed, so a crash
    part-way through never leaves a half-written model at ``path``.
    """
    _write_atomically(path, lambda tmp_path: joblib.dump(pipeline, tmp_path))


def metadata_path(model_path: Path) -> Path:
    """Return the metadata path for a model: ``model.joblib`` -> ``model.json``."""
    return model_path.with_suffix(".json")


def file_sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of the file at ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_metadata(
    metadata: ModelMetadata, model_path: Path = DEFAULT_MODEL_PATH
) -> Path:
    """Write ``metadata`` as JSON next to ``model_path`` and return its path."""
    path = metadata_path(model_path)
    text = json.dumps(asdict(metadata), indent=2, sort_keys=True) + "\n"
    _write_atomically(path, lambda tmp: tmp.write_text(text, encoding="utf-8"))
    return path


def load_metadata(model_path: Path = DEFAULT_MODEL_PATH) -> ModelMetadata:
    """Return the metadata stored next to ``model_path``.

    Raises ``ModelLoadError`` if the file is missing, is not the JSON that
    :func:`save_metadata` writes, or describes a different model file than the
    one at ``model_path`` (for example after a model was replaced by hand, or
    training crashed between writing the two files).
    """
    path = metadata_path(model_path)
    if not path.is_file():
        raise ModelLoadError(f"No metadata at {path}. Retrain to create it.")
    try:
        metadata = ModelMetadata(**json.loads(path.read_text(encoding="utf-8")))
    except (ValueError, TypeError) as exc:
        # ValueError: not JSON. TypeError: not an object, or missing/extra keys.
        raise ModelLoadError(f"Could not read the metadata at {path}: {exc}") from exc
    if model_path.is_file() and metadata.model_sha256 != file_sha256(model_path):
        raise ModelLoadError(
            f"{path} describes a different model than {model_path}. Retrain the model."
        )
    return metadata


def check_feature_columns(
    model: Pipeline, expected: Sequence[str] = FEATURE_COLUMNS
) -> None:
    """Raise ``ModelLoadError`` unless ``model`` was fitted on ``expected``.

    scikit-learn records the column names of the DataFrame a model was fitted
    on (``feature_names_in_``). If they differ from the columns the API sends,
    every ``predict`` call would raise (a 500 on each request while
    ``/health`` says "ok"), so the model is refused when it is loaded
    instead. The order is checked too, because scikit-learn's estimators
    reject the same names in another order as well.
    """
    try:
        fitted = list(model.feature_names_in_)
    except AttributeError:
        # Unfitted, or fitted on a bare array: no column names to compare.
        raise ModelLoadError(
            "The model has no recorded input columns: it is unfitted or was not "
            "trained on a DataFrame. Retrain it with: python -m ml_api.train"
        ) from None
    if fitted != list(expected):
        missing = [col for col in expected if col not in fitted]
        unexpected = [col for col in fitted if col not in expected]
        details = []
        if missing:
            details.append(f"missing {missing}")
        if unexpected:
            details.append(f"unexpected {unexpected}")
        if not details:
            details.append("same columns in a different order")
        raise ModelLoadError(
            f"The model was trained on other input columns than the API sends "
            f"({'; '.join(details)}). Retrain it with: python -m ml_api.train"
        )


def load_model(path: Path = DEFAULT_MODEL_PATH) -> Pipeline:
    """Return the pipeline stored at ``path``.

    Raises ``ModelLoadError`` if the file is missing, cannot be read (truncated
    or not a joblib file), does not hold a scikit-learn ``Pipeline``, was not
    fitted on the API's input columns (:func:`check_feature_columns`), or was
    saved with a different scikit-learn version. scikit-learn only warns about
    the last case, but the predictions could be silently wrong, so here it is
    an error. One exception type for every "this file is unusable" case lets
    callers such as the API handle them all the same way.
    """
    if not path.is_file():
        raise ModelLoadError(
            f"No model at {path}. Train one with: python -m ml_api.train"
        )
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        try:
            model = joblib.load(path)
        except InconsistentVersionWarning as exc:
            raise ModelLoadError(
                f"{path} was saved with scikit-learn {exc.original_sklearn_version} "
                f"but {exc.current_sklearn_version} is installed. Retrain the model."
            ) from exc
        except Exception as exc:
            # Unpickling a damaged file can fail with almost any exception type
            # (EOFError, KeyError, UnpicklingError, ...), so catch them broadly.
            raise ModelLoadError(
                f"Could not read the model at {path} ({type(exc).__name__}). "
                "Retrain it with: python -m ml_api.train"
            ) from exc
    if not isinstance(model, Pipeline):
        raise ModelLoadError(
            f"{path} holds a {type(model).__name__}, not a scikit-learn Pipeline."
        )
    try:
        check_feature_columns(model)
    except ModelLoadError as exc:
        # Name the file, as every other load error does.
        raise ModelLoadError(f"{path}: {exc}") from None
    return model
