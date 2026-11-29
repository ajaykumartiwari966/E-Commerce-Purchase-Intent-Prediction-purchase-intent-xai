from fastapi.testclient import TestClient

from src.api.app import app

client = TestClient(app)

SAMPLE_PAYLOAD = {
    "Administrative": 2,
    "Administrative_Duration": 45.0,
    "Informational": 0,
    "Informational_Duration": 0.0,
    "ProductRelated": 20,
    "ProductRelated_Duration": 600.0,
    "BounceRates": 0.01,
    "ExitRates": 0.02,
    "PageValues": 22.0,
    "SpecialDay": 0.0,
    "Month": "Nov",
    "OperatingSystems": 2,
    "Browser": 2,
    "Region": 1,
    "TrafficType": 2,
    "VisitorType": "Returning_Visitor",
    "Weekend": False,
}


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_model_info_endpoint():
    resp = client.get("/model-info")
    assert resp.status_code == 200
    body = resp.json()
    assert "best_model" in body
    assert "test_metrics" in body


def test_predict_endpoint():
    resp = client.post("/predict", json=SAMPLE_PAYLOAD)
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["conversion_probability"] <= 1.0
    assert body["predicted_conversion"] in (0, 1)
    assert len(body["top_shap_drivers"]) > 0


def test_explain_lime_endpoint():
    resp = client.post("/explain/lime", json=SAMPLE_PAYLOAD)
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["conversion_probability"] <= 1.0
    assert len(body["lime_rules"]) > 0
