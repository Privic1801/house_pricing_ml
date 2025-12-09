import os
import sys

# 👇 Add the project root folder to Python's import path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from fastapi.testclient import TestClient
from app import app

client = TestClient(app)


def test_root_endpoint():
    resp = client.get("/")
    assert resp.status_code == 200
    data = resp.json()
    assert "message" in data
    assert "num_features" in data
    assert data["num_features"] > 0


def test_predict_valid_request():
    payload = {
        "houses": [
            {
                "MSSubClass": 20,
                "MSZoning": "RL",
                "LotArea": 8450,
                "Neighborhood": "CollgCr",
                "OverallQual": 7,
                "YearBuilt": 2003,
                "GrLivArea": 1710,
                "FullBath": 2,
                "BedroomAbvGr": 3
            }
        ]
    }

    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "predictions" in data
    assert len(data["predictions"]) == 1


def test_predict_empty_list():
    payload = {"houses": []}
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 400
