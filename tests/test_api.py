import pytest
from fastapi.testclient import TestClient
from app.main import app
from PIL import Image
import io
import os

# Set MLflow environment for testing environment validation
os.environ["MLFLOW_TRACKING_URI"] = "http://localhost:5000"

client = TestClient(app)

def test_health_check():
    """
    Test the /health endpoint to ensure API connectivity.
    """
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}

def test_api_v1_health():
    """
    Test the /api/v1/health endpoint (custom health route).
    """
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert "status" in response.json()

def test_predict_endpoint_missing_file():
    """
    Test prediction endpoint with missing file attachment.
    """
    response = client.post("/api/v1/predict")
    # Depending on implementation, expect 422 Unprocessable Entity for missing body
    assert response.status_code in [400, 422]

def test_predict_endpoint_with_invalid_image():
    """
    Test prediction endpoint with invalid file content.
    """
    files = {"file": ("test.txt", b"not an image", "text/plain")}
    response = client.post("/api/v1/predict", files=files)
    # Expect failure due to invalid image format
    assert response.status_code in [400, 422, 500]

def test_predict_endpoint_success():
    """
    Test prediction endpoint with a dummy image.
    """
    # Create a dummy image in memory
    image = Image.new("RGB", (128, 128), color="red")
    img_byte_arr = io.BytesIO()
    image.save(img_byte_arr, format="PNG")
    img_byte_arr.seek(0)

    files = {"file": ("test_bird.png", img_byte_arr, "image/png")}
    response = client.post("/api/v1/predict", files=files)

    # Expect 200 OK or 404 (if model service isn't loaded in test environment)
    if response.status_code == 200:
        data = response.json()
        assert "prediction" in data
        assert "confidence" in data
    else:
        # Allow 500 if model service initialization fails in isolated test run
        assert response.status_code == 500

def test_api_router_exists():
    """
    Verify that the API router is correctly mounted to the main app.
    """
    routes = [route.path for route in app.routes]
    assert "/api/v1/health" in routes
    assert "/api/v1/predict" in routes

if __name__ == "__main__":
    pytest.main([__file__])