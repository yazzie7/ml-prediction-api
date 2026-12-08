"""Feature engineering used inside the model pipeline.

A saved pipeline stores this function by import path, not by source code. It
must therefore live in a module that is always imported, never in one run as a
script: from ``python -m ml_api.train`` the path would be recorded as
``__main__.add_ratio_features``, which no other process can find.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_ratio_features(X: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``X`` with a bedrooms-per-room column added.

    A zero room count gives NaN rather than infinity: the model accepts
    missing values but rejects infinite ones.
    """
    rooms = X["AveRooms"].replace(0, np.nan)
    return X.assign(BedrmsPerRoom=X["AveBedrms"] / rooms)
