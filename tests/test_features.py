import pandas as pd

from ml_api.features import add_ratio_features


def test_add_ratio_features_computes_ratio_without_changing_input():
    X = pd.DataFrame({"AveRooms": [4.0, 5.0], "AveBedrms": [1.0, 2.0]})

    result = add_ratio_features(X)

    assert result["BedrmsPerRoom"].tolist() == [0.25, 0.4]
    assert "BedrmsPerRoom" not in X.columns


def test_zero_rooms_gives_nan_not_infinity():
    X = pd.DataFrame({"AveRooms": [0.0], "AveBedrms": [1.0]})

    assert add_ratio_features(X)["BedrmsPerRoom"].isna().all()
