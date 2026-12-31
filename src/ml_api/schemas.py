"""Request and response bodies for the prediction API.

Field names match the dataset columns (``ml_api.data.FEATURE_COLUMNS``), so a
request maps straight onto the frame the model was trained on with no
renaming layer in between.

Validation rejects values that cannot describe a real census block group
(negative counts, zero rooms, more bedrooms than rooms, infinities) and
locations outside California,
which the model knows nothing about. It does not reject values that are merely
unusual: the API should not guess where the training data ends.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator


class HouseFeatures(BaseModel):
    """The eight inputs for one census block group."""

    # Unknown fields are an error rather than ignored, so a typo such as
    # "MedIncome" fails loudly instead of being dropped. NaN and infinity are
    # rejected because the model would return a meaningless number for them.
    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={
            "examples": [
                {
                    "MedInc": 8.3252,
                    "HouseAge": 41.0,
                    "AveRooms": 6.984,
                    "AveBedrms": 1.024,
                    "Population": 322.0,
                    "AveOccup": 2.556,
                    "Latitude": 37.88,
                    "Longitude": -122.23,
                }
            ]
        },
    )

    MedInc: float = Field(gt=0, description="Median income in $10,000s")
    HouseAge: float = Field(ge=0, description="Median house age in years")
    AveRooms: float = Field(gt=0, description="Average rooms per household")
    AveBedrms: float = Field(ge=0, description="Average bedrooms per household")
    Population: float = Field(ge=0, description="Block group population")
    AveOccup: float = Field(gt=0, description="Average household members")
    Latitude: float = Field(ge=32.0, le=42.0, description="Degrees north (California)")
    Longitude: float = Field(
        ge=-125.0, le=-114.0, description="Degrees east (California)"
    )

    @field_validator("AveBedrms")
    @classmethod
    def bedrooms_within_rooms(cls, value: float, info: ValidationInfo) -> float:
        """Reject more bedrooms than rooms: a bedroom is one of the rooms.

        Attached to ``AveBedrms`` rather than to the whole model, so the error's
        ``loc`` names a field like every other validation error. Fields are
        validated in declaration order, so ``AveRooms`` is already checked
        here; if it failed, it is missing from ``info.data`` and its own error
        is enough.
        """
        rooms = info.data.get("AveRooms")
        if rooms is not None and value > rooms:
            raise ValueError(
                f"AveBedrms ({value}) cannot be greater than AveRooms ({rooms}): "
                "bedrooms are counted among the rooms"
            )
        return value


#: Most rows one ``/predict/batch`` request may carry. Bounds the memory and
#: CPU time a single request can take; bigger jobs are split by the client.
MAX_BATCH_SIZE = 1000

#: The single-row examples, reused so the batch example cannot drift from them.
_FEATURE_EXAMPLES = HouseFeatures.model_config["json_schema_extra"]["examples"]


class BatchPredictionRequest(BaseModel):
    """Several block groups to score in one request.

    The rows sit under an ``instances`` key rather than being a bare JSON
    list, so fields can be added later without breaking existing clients.
    """

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{"instances": _FEATURE_EXAMPLES}]},
    )

    instances: list[HouseFeatures] = Field(
        min_length=1,
        max_length=MAX_BATCH_SIZE,
        description=f"Between 1 and {MAX_BATCH_SIZE} block groups",
    )


class PredictionResponse(BaseModel):
    """The model's estimate for one block group."""

    median_house_value: float = Field(
        description="Predicted median house value in US dollars"
    )
    outside_training_range: list[str] | None = Field(
        default=None,
        description="Inputs whose value lies outside the range seen in training, "
        "where the model extrapolates; empty if none, null if the served model "
        "has no recorded ranges",
    )


class BatchPredictionResponse(BaseModel):
    """One estimate per requested row, in the same order as the request."""

    median_house_values: list[float] = Field(
        description="Predicted median house values in US dollars, in request order"
    )
    outside_training_range: list[list[str] | None] = Field(
        description="Per row, in request order, the inputs outside the range "
        "seen in training (as for /predict)",
    )


class CrossValidationInfo(BaseModel):
    """RMSE over the cross-validation folds, in units of $100,000."""

    rmse_mean: float = Field(description="Average RMSE over the folds")
    rmse_std: float = Field(description="Standard deviation of the folds' RMSE")
    n_folds: int = Field(description="Number of folds")


class FeatureImportanceInfo(BaseModel):
    """How much the model relies on one input column."""

    feature: str = Field(description="Input column name")
    rmse_increase: float = Field(
        description="Rise in test RMSE ($100,000s) when the column is shuffled"
    )


class FeatureRangeInfo(BaseModel):
    """The smallest and largest value one input took in the training rows."""

    min: float = Field(description="Smallest training value")
    max: float = Field(description="Largest training value")


class ModelInfoResponse(BaseModel):
    """Which model is serving and how well it scored when it was trained.

    Mirrors ``ml_api.model_store.ModelMetadata`` field for field, so the JSON
    file on disk and the HTTP response describe a model the same way.
    """

    trained_at: str = Field(description="When training finished (ISO 8601, UTC)")
    package_version: str = Field(description="ml_api version that trained the model")
    sklearn_version: str = Field(description="scikit-learn version used for training")
    feature_columns: list[str] = Field(description="Input columns, in model order")
    n_train_rows: int = Field(description="Rows the model was fitted on")
    n_test_rows: int = Field(description="Held-out rows the metrics come from")
    metrics: dict[str, float] = Field(
        description="Test-set MAE, RMSE and R² in units of $100,000 (R² unitless)"
    )
    baseline_metrics: dict[str, float] = Field(
        description="The same scores for a predict-the-mean baseline"
    )
    model_sha256: str = Field(description="SHA-256 of the model file being served")
    cross_validation: CrossValidationInfo | None = Field(
        default=None,
        description="Cross-validation on the training rows; null if not recorded",
    )
    feature_importance: list[FeatureImportanceInfo] | None = Field(
        default=None,
        description="Input columns by permutation importance on the test set, "
        "most important first; null if not recorded",
    )
    feature_ranges: dict[str, FeatureRangeInfo] | None = Field(
        default=None,
        description="Smallest and largest value of each input in the training "
        "rows, keyed by column; null if not recorded",
    )


class HealthResponse(BaseModel):
    """Service status: ``ok`` once a model is loaded, otherwise ``unavailable``."""

    status: str
    detail: str | None = None
