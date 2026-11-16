
from app import create_app


def test_health_endpoint():
    app = create_app({
        "TESTING": True,
        "SECRET_KEY": "test-secret"
    })

    client = app.test_client()

    response = client.get("/health")

    assert response.status_code == 200

    data = response.get_json()

    assert data["status"] == "ok"
    assert data["application"] == "GraphCart AI"
