from fastapi.testclient import TestClient
from app.main import app

SAMPLE_LEGIT = {
    "income": 0.3,
    "name_email_similarity": 0.9865,
    "prev_address_months_count": -1,
    "current_address_months_count": 25,
    "customer_age": 40,
    "days_since_request": 0.0067,
    "intended_balcon_amount": 102.45,
    "payment_type": "AA",
    "zip_count_4w": 1059,
    "velocity_6h": 13096.0,
    "velocity_24h": 7850.0,
    "velocity_4w": 6742.0,
    "bank_branch_count_8w": 5,
    "date_of_birth_distinct_emails_4w": 5,
    "employment_status": "CB",
    "credit_risk_score": 163,
    "email_is_free": 1,
    "housing_status": "BC",
    "phone_home_valid": 0,
    "phone_mobile_valid": 1,
    "bank_months_count": 9,
    "has_other_cards": 0,
    "proposed_credit_limit": 1500.0,
    "foreign_request": 0,
    "source": "INTERNET",
    "session_length_in_minutes": 16.22,
    "device_os": "linux",
    "keep_alive_session": 1,
    "device_distinct_emails_8w": 1,
    "device_fraud_count": 0,
}

SAMPLE_HIGH_RISK = {
    **SAMPLE_LEGIT,
    "name_email_similarity": 0.08,
    "current_address_months_count": 1,
    "customer_age": 20,
    "credit_risk_score": 310,
    "housing_status": "BA",
    "phone_home_valid": 0,
    "phone_mobile_valid": 0,
    "proposed_credit_limit": 2000.0,
    "device_os": "windows",
    "keep_alive_session": 0,
    "device_distinct_emails_8w": 4,
}


def test_health_endpoint():
    with TestClient(app) as client:
        res = client.get("/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "healthy"
        assert "optimal_threshold" in body


def test_single_prediction():
    with TestClient(app) as client:
        res = client.post("/predict", json=SAMPLE_HIGH_RISK)
        assert res.status_code == 200
        body = res.json()
        assert 0.0 <= body["fraud_probability"] <= 1.0
        assert body["risk_tier"] in {"LOW", "MEDIUM", "HIGH"}
        assert len(body["top_risk_factors"]) == 3
        assert body["top_risk_factors"][0]["direction"] in {
            "INCREASES_RISK",
            "DECREASES_RISK",
        }


def test_batch_prediction():
    with TestClient(app) as client:
        res = client.post(
            "/predict/batch",
            json={"applications": [SAMPLE_LEGIT, SAMPLE_HIGH_RISK]},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["count"] == 2
        assert len(body["predictions"]) == 2


def test_schema_validation_rejects_invalid_input():
    invalid_payload = {**SAMPLE_LEGIT, "income": 5.0, "device_os": "android"}
    with TestClient(app) as client:
        res = client.post("/predict", json=invalid_payload)
        assert res.status_code == 422