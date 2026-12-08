"""Save the trained pipeline to disk and load it back.

joblib files are pickles, and loading a pickle can run arbitrary code. Only
load model files you produced yourself.
"""

from __future__ import annotations

import os
import tempfile
import warnings
from pathlib import Path

import joblib
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.pipeline import Pipeline

#: Default artifact location, relative to the directory the command runs in.
DEFAULT_MODEL_PATH = Path("models/model.joblib")


class ModelLoadError(RuntimeError):
    """The model file is missing or cannot be used by this environment."""


def save_model(pipeline: Pipeline, path: Path = DEFAULT_MODEL_PATH) -> None:
    """Write ``pipeline`` to ``path``, creating parent directories if needed.

    The file is written under a temporary name and then renamed, so a crash
    part-way through never leaves a half-written model at ``path``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    # Same directory as the target: a rename is only atomic within a filesystem.
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp_dir:
        tmp_path = Path(tmp_dir) / path.name
        joblib.dump(pipeline, tmp_path)
        os.replace(tmp_path, path)


def load_model(path: Path = DEFAULT_MODEL_PATH) -> Pipeline:
    """Return the pipeline stored at ``path``.

    Raises ``ModelLoadError`` if the file is missing, or was saved with a
    different scikit-learn version. scikit-learn only warns about the latter,
    but the predictions could be silently wrong, so here it is an error.
    """
    if not path.is_file():
        raise ModelLoadError(
            f"No model at {path}. Train one with: python -m ml_api.train"
        )
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        try:
            return joblib.load(path)
        except InconsistentVersionWarning as exc:
            raise ModelLoadError(
                f"{path} was saved with scikit-learn {exc.original_sklearn_version} "
                f"but {exc.current_sklearn_version} is installed. Retrain the model."
            ) from exc
