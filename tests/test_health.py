import pytest
from fastapi.testclient import TestClient
from concept_engine.api.main import app


class TestHealthEndpoint:
    """Test cases for Concept Engine health endpoint."""
    
    def setup_method(self):
        """Set up test client."""
        self.client = TestClient(app)
    
    def test_health_endpoint_returns_ok(self):
        """Test that /health endpoint returns 200 OK."""
        response = self.client.get("/health")
        
        assert response.status_code == 200
        data = response.json()
        
        assert data["status"] == "ok"
        assert data["service"] == "concept-engine"
        assert data["version"] == "1.0.0"
    
    def test_health_endpoint_content_type(self):
        """Test that /health endpoint returns JSON content type."""
        response = self.client.get("/health")
        
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/json"
    
    def test_health_endpoint_methods(self):
        """Test that /health endpoint only accepts GET requests."""
        # Test GET (should work)
        response = self.client.get("/health")
        assert response.status_code == 200
        
        # Test POST (should not work)
        response = self.client.post("/health")
        assert response.status_code == 405
        
        # Test PUT (should not work)
        response = self.client.put("/health")
        assert response.status_code == 405
        
        # Test DELETE (should not work)
        response = self.client.delete("/health")
        assert response.status_code == 405
