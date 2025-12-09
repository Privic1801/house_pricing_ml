from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

MODEL_PATH = Path("model.joblib")


@pytest.fixture(scope="session")
def artifact():
    if not MODEL_PATH.exists():
        pytest.skip("model.joblib not found. Run train_model.py before tests.")
    return joblib.load(MODEL_PATH)


def test_model_can_predict_on_simple_input(artifact):
    pipeline = artifact["model"]
    feature_cols = artifact["feature_columns"]

    row = {
        "MSSubClass": 20,
        "MSZoning": "RL",
        "LotArea": 8450,
        "Neighborhood": "CollgCr",
        "OverallQual": 7,
        "YearBuilt": 2003,
        "GrLivArea": 1710,
        "FullBath": 2,
        "BedroomAbvGr": 3,
    }

    df = pd.DataFrame([row]).reindex(columns=feature_cols)
    preds = pipeline.predict(df)

    assert preds.shape == (1,)
    assert np.isfinite(preds[0])


def test_model_predictions_non_negative(artifact):
    pipeline = artifact["model"]
    feature_cols = artifact["feature_columns"]

    df = pd.DataFrame(
        [
            {
                "MSSubClass": 60,
                "MSZoning": "RL",
                "LotArea": 9000,
                "Neighborhood": "CollgCr",
                "OverallQual": 5,
                "YearBuilt": 1999,
                "GrLivArea": 1500,
            }
        ]
    ).reindex(columns=feature_cols)

    preds = pipeline.predict(df)

    assert preds[0] >= 0.0
