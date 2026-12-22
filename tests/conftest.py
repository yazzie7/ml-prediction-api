"""Shared pytest fixtures."""

import numpy as np
import pandas as pd
import pytest

from ml_api.data import FEATURE_COLUMNS, TARGET_COLUMN


@pytest.fixture
def housing_frame() -> pd.DataFrame:
    """A small synthetic frame shaped like the California Housing data.

    Tests use this instead of the real dataset so they run offline and fast.
    """
    rng = np.random.default_rng(0)
    n_rows = 100
    frame = pd.DataFrame(
        rng.uniform(0.5, 10.0, size=(n_rows, len(FEATURE_COLUMNS))),
        columns=FEATURE_COLUMNS,
    )
    frame[TARGET_COLUMN] = 0.4 * frame["MedInc"] + rng.normal(0, 0.1, n_rows)
    # Keep the rows ones the API accepts: inside California, and with fewer
    # bedrooms than rooms. Drawn last so the other columns stay as they were.
    frame["AveBedrms"] = frame["AveRooms"] * rng.uniform(0.1, 0.5, n_rows)
    frame["Latitude"] = rng.uniform(32.6, 41.9, n_rows)
    frame["Longitude"] = rng.uniform(-124.3, -114.4, n_rows)
    return frame
