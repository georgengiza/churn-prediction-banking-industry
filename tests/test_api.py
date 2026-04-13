import pytest
from unittest.mock import patch
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)

# ---------------------------------------------------------------------------
# Minimal valid customer payload
# ---------------------------------------------------------------------------

VALID_PAYLOAD = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": 1,
    "Dependents": 0,
    "tenure": 12,
    "PhoneService": 1,
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": 1,
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 56.95,
    "TotalCharges": 683.40,
}

MOCK_PREDICTION = {
    "churn_probability": 0.35,
    "churn_prediction": 0,
    "model_used": "random_forest",
}


# ---------------------------------------------------------------------------
# Health / root endpoints
# ---------------------------------------------------------------------------

class TestHealthEndpoints:
    def test_root_returns_200(self):
        response = client.get("/")
        assert response.status_code == 200

    def test_root_contains_message(self):
        response = client.get("/")
        assert "message" in response.json()

    def test_health_returns_200(self):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_status_healthy(self):
        response = client.get("/health")
        assert response.json() == {"status": "healthy"}


# ---------------------------------------------------------------------------
# POST /predict — happy path
# ---------------------------------------------------------------------------

class TestPredictEndpointHappyPath:
    def test_predict_returns_200(self):
        with patch("api.main.predict_churn", return_value=MOCK_PREDICTION.copy()):
            response = client.post("/predict", json=VALID_PAYLOAD)
        assert response.status_code == 200

    def test_predict_response_has_required_keys(self):
        with patch("api.main.predict_churn", return_value=MOCK_PREDICTION.copy()):
            response = client.post("/predict", json=VALID_PAYLOAD)
        body = response.json()
        for key in ("churn_probability", "churn_prediction", "model_used", "risk_level"):
            assert key in body, f"Missing key: {key}"

    def test_predict_churn_probability_in_range(self):
        with patch("api.main.predict_churn", return_value=MOCK_PREDICTION.copy()):
            response = client.post("/predict", json=VALID_PAYLOAD)
        prob = response.json()["churn_probability"]
        assert 0.0 <= prob <= 1.0

    def test_predict_churn_prediction_is_binary(self):
        with patch("api.main.predict_churn", return_value=MOCK_PREDICTION.copy()):
            response = client.post("/predict", json=VALID_PAYLOAD)
        pred = response.json()["churn_prediction"]
        assert pred in (0, 1)

    def test_predict_model_used_echoed(self):
        with patch("api.main.predict_churn", return_value=MOCK_PREDICTION.copy()):
            response = client.post("/predict?model=random_forest", json=VALID_PAYLOAD)
        assert response.json()["model_used"] == "random_forest"

    def test_predict_default_model_is_random_forest(self):
        captured = {}

        def fake_predict(data, model_name):
            captured['model_name'] = model_name
            return MOCK_PREDICTION.copy()

        with patch("api.main.predict_churn", side_effect=fake_predict):
            client.post("/predict", json=VALID_PAYLOAD)

        assert captured.get('model_name') == "random_forest"

    def test_predict_logistic_regression_model_accepted(self):
        lr_prediction = {**MOCK_PREDICTION, "model_used": "logistic_regression"}
        with patch("api.main.predict_churn", return_value=lr_prediction):
            response = client.post("/predict?model=logistic_regression", json=VALID_PAYLOAD)
        assert response.status_code == 200
        assert response.json()["model_used"] == "logistic_regression"


# ---------------------------------------------------------------------------
# POST /predict — risk level logic
# ---------------------------------------------------------------------------

class TestRiskLevel:
    @pytest.mark.parametrize("prob,expected_risk", [
        (0.10, "Low"),
        (0.29, "Low"),
        (0.30, "Medium"),
        (0.59, "Medium"),
        (0.60, "High"),
        (0.95, "High"),
    ])
    def test_risk_level_thresholds(self, prob, expected_risk):
        mock_result = {"churn_probability": prob, "churn_prediction": int(prob >= 0.5), "model_used": "random_forest"}
        with patch("api.main.predict_churn", return_value=mock_result):
            response = client.post("/predict", json=VALID_PAYLOAD)
        assert response.json()["risk_level"] == expected_risk


# ---------------------------------------------------------------------------
# POST /predict — validation errors
# ---------------------------------------------------------------------------

class TestPredictValidation:
    def test_missing_required_field_returns_422(self):
        payload = {k: v for k, v in VALID_PAYLOAD.items() if k != "tenure"}
        response = client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_negative_tenure_returns_422(self):
        payload = {**VALID_PAYLOAD, "tenure": -1}
        response = client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_senior_citizen_out_of_range_returns_422(self):
        payload = {**VALID_PAYLOAD, "SeniorCitizen": 2}
        response = client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_negative_monthly_charges_returns_422(self):
        payload = {**VALID_PAYLOAD, "MonthlyCharges": -10.0}
        response = client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_invalid_model_query_param_returns_422(self):
        with patch("api.main.predict_churn", return_value=MOCK_PREDICTION.copy()):
            response = client.post("/predict?model=xgboost", json=VALID_PAYLOAD)
        assert response.status_code == 422

    def test_empty_body_returns_422(self):
        response = client.post("/predict", json={})
        assert response.status_code == 422


# ---------------------------------------------------------------------------
# POST /predict — optional fields
# ---------------------------------------------------------------------------

class TestOptionalFields:
    def test_optional_tenure_group_accepted(self):
        payload = {**VALID_PAYLOAD, "TenureGroup": "1-2yr"}
        with patch("api.main.predict_churn", return_value=MOCK_PREDICTION.copy()):
            response = client.post("/predict", json=payload)
        assert response.status_code == 200

    def test_optional_avg_monthly_charge_accepted(self):
        payload = {**VALID_PAYLOAD, "AvgMonthlyCharge": 56.95}
        with patch("api.main.predict_churn", return_value=MOCK_PREDICTION.copy()):
            response = client.post("/predict", json=payload)
        assert response.status_code == 200

    def test_none_optional_fields_excluded_from_dict(self):
        captured = {}

        def fake_predict(data, model_name):
            captured['data'] = data
            return MOCK_PREDICTION.copy()

        with patch("api.main.predict_churn", side_effect=fake_predict):
            client.post("/predict", json=VALID_PAYLOAD)

        assert "TenureGroup" not in captured.get('data', {})
        assert "AvgMonthlyCharge" not in captured.get('data', {})


# ---------------------------------------------------------------------------
# POST /predict — error propagation
# ---------------------------------------------------------------------------

class TestPredictErrorHandling:
    def test_model_exception_returns_500(self):
        with patch("api.main.predict_churn", side_effect=Exception("model not found")):
            response = client.post("/predict", json=VALID_PAYLOAD)
        assert response.status_code == 500

    def test_500_response_contains_detail(self):
        with patch("api.main.predict_churn", side_effect=Exception("model not found")):
            response = client.post("/predict", json=VALID_PAYLOAD)
        assert "detail" in response.json()
