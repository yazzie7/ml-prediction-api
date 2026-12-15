"""Request and response bodies for the prediction API.

Field names match the dataset columns (``ml_api.data.FEATURE_COLUMNS``), so a
request maps straight onto the frame the model was trained on with no
renaming layer in between.

Validation rejects values that cannot describe a real census block group
(negative counts, zero rooms, infinities) and locations outside California,
which the model knows nothing about. It does not reject values that are merely
unusual: the API should not guess where the training data ends.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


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


#: Most rows one ``/predict/batch`` request may carry. Bounds the memory and
#: CPU time a single request can take; bigger jobs are split by the client.
MAX_BATCH_SIZE = 1000


class BatchPredictionRequest(BaseModel):
    """Several block groups to score in one request.

    The rows sit under an ``instances`` key rather than being a bare JSON
    list, so fields can be added later without breaking existing clients.
    """

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {"instances": HouseFeatures.model_config["json_schema_extra"]["examples"]}
            ]
        },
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


class BatchPredictionResponse(BaseModel):
    """One estimate per requested row, in the same order as the request."""

    median_house_values: list[float] = Field(
        description="Predicted median house values in US dollars, in request order"
    )


class HealthResponse(BaseModel):
    """Service status: ``ok`` once a model is loaded, otherwise ``unavailable``."""

    status: str
    detail: str | None = None
