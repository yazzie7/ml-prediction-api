"""FastAPI app that serves the trained house-price model.

Run it with::

    PYTHONPATH=src uvicorn ml_api.api:app

The model is loaded once, when the app starts, from ``models/model.joblib``
or from the path in the ``MODEL_PATH`` environment variable. If it cannot be
loaded the app still starts, but ``/health`` and the predict endpoints answer
503 with the reason, so the problem is visible from outside instead of only in
logs.

``GET /model`` serves the metadata training wrote next to the model (when it
was trained, its test scores, the model file's hash). The metadata is
informational: if it is missing or belongs to another model file, predictions
still work and only ``/model`` answers 404 with the reason.

Each prediction also lists the inputs that lie outside the range of values
the model was trained on (see :mod:`ml_api.ranges`), or ``null`` when the
metadata holding those ranges could not be loaded.

Every response has an ``X-Request-ID`` header and every request one line in
the ``ml_api.access`` log (see :mod:`ml_api.request_log`).
"""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response, status
from sklearn.pipeline import Pipeline

from ml_api import __version__
from ml_api.data import FEATURE_COLUMNS
from ml_api.model_store import (
    DEFAULT_MODEL_PATH,
    ModelLoadError,
    load_metadata,
    load_model,
)
from ml_api.ranges import FeatureRanges, columns_outside_ranges
from ml_api.request_log import log_requests
from ml_api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    HouseFeatures,
    ModelInfoResponse,
    PredictionResponse,
)

logger = logging.getLogger(__name__)

#: Environment variable that overrides where the model is loaded from.
MODEL_PATH_ENV = "MODEL_PATH"

#: The dataset's target is in units of $100,000; responses are in dollars.
TARGET_UNIT_USD = 100_000


def model_path_from_env() -> Path:
    """Return the model path from ``MODEL_PATH``, or the default location."""
    return Path(os.environ.get(MODEL_PATH_ENV, DEFAULT_MODEL_PATH))


def create_app(model_path: Path | None = None) -> FastAPI:
    """Build the app. ``model_path`` defaults to :func:`model_path_from_env`.

    A factory rather than a module-level app lets tests create apps that load
    different model files without patching globals.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        path = model_path or model_path_from_env()
        app.state.model = None
        app.state.model_error = None
        app.state.metadata = None
        app.state.metadata_error = None
        try:
            app.state.model = load_model(path)
            logger.info("Loaded model from %s", path)
        except ModelLoadError as exc:
            app.state.model_error = str(exc)
            logger.error("Model not loaded: %s", exc)
        if app.state.model is not None:
            # Loaded right after the model, so the hash check in
            # load_metadata() compares against the file that is being served.
            try:
                app.state.metadata = load_metadata(path)
            except ModelLoadError as exc:
                app.state.metadata_error = str(exc)
                logger.warning("Model metadata not loaded: %s", exc)
        yield

    app = FastAPI(
        title="House Price Prediction API",
        description="Predicts California median house values from census data.",
        version=__version__,
        lifespan=lifespan,
    )
    # Outermost of the app's own layers, so the logged duration and status
    # cover validation errors (422) and every route.
    app.middleware("http")(log_requests)

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request, response: Response) -> HealthResponse:
        """Report whether the service can make predictions."""
        if request.app.state.model is None:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
            return HealthResponse(
                status="unavailable", detail=request.app.state.model_error
            )
        return HealthResponse(status="ok")

    @app.get(
        "/model",
        response_model=ModelInfoResponse,
        responses={
            404: {"description": "The model is loaded but has no usable metadata"},
            503: {"description": "No model is loaded"},
        },
    )
    def model_info(request: Request) -> ModelInfoResponse:
        """Describe the model being served: when it was trained and how well."""
        # 503 before 404: without a model there is nothing to describe.
        loaded_model(request)
        metadata = request.app.state.metadata
        if metadata is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=request.app.state.metadata_error,
            )
        return ModelInfoResponse(**asdict(metadata))

    # Plain ``def`` routes (not ``async def``): FastAPI runs them in a worker
    # thread, so a CPU-bound predict call does not block the event loop.
    @app.post("/predict", response_model=PredictionResponse)
    def predict(features: HouseFeatures, request: Request) -> PredictionResponse:
        """Predict the median house value for one block group."""
        model = loaded_model(request)
        return PredictionResponse(
            median_house_value=predict_value(model, features),
            outside_training_range=flag_rows([features], training_ranges(request))[0],
        )

    @app.post("/predict/batch", response_model=BatchPredictionResponse)
    def predict_batch(
        batch: BatchPredictionRequest, request: Request
    ) -> BatchPredictionResponse:
        """Predict median house values for up to ``MAX_BATCH_SIZE`` block groups."""
        model = loaded_model(request)
        return BatchPredictionResponse(
            median_house_values=predict_values(model, batch.instances),
            outside_training_range=flag_rows(batch.instances, training_ranges(request)),
        )

    return app


def loaded_model(request: Request) -> Pipeline:
    """Return the app's model, or raise 503 with the reason it is missing."""
    model = request.app.state.model
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=request.app.state.model_error,
        )
    return model


def predict_values(model: Pipeline, rows: Sequence[HouseFeatures]) -> list[float]:
    """Return the model's predictions for ``rows`` in US dollars, in order.

    All rows go to the model in one ``predict`` call: scikit-learn works on
    whole arrays, so scoring 1,000 rows at once costs far less than 1,000
    single-row calls.
    """
    frame = pd.DataFrame([row.model_dump() for row in rows], columns=FEATURE_COLUMNS)
    return [float(value) * TARGET_UNIT_USD for value in model.predict(frame)]


def training_ranges(request: Request) -> FeatureRanges | None:
    """Return the served model's training ranges, or ``None`` if unknown."""
    metadata = request.app.state.metadata
    return metadata.feature_ranges if metadata is not None else None


def flag_rows(
    rows: Sequence[HouseFeatures], ranges: FeatureRanges | None
) -> list[list[str] | None]:
    """Return, per row, the inputs outside the training ranges.

    Every entry is ``None`` when the ranges are unknown (no metadata, or
    metadata written before ranges were recorded): an empty list would claim
    the row was checked and found inside them.
    """
    if ranges is None:
        return [None] * len(rows)
    return [columns_outside_ranges(row.model_dump(), ranges) for row in rows]


def predict_value(model: Pipeline, features: HouseFeatures) -> float:
    """Return the model's prediction for ``features`` in US dollars."""
    return predict_values(model, [features])[0]


app = create_app()
