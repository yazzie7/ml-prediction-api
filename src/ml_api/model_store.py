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

    Raises ``ModelLoadError`` if the file is missing, cannot be read (truncated
    or not a joblib file), does not hold a scikit-learn ``Pipeline``, or was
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
    return model
