import pytest
from fastapi.testclient import TestClient
from app.main import app
import numpy as np
from app.config import get_settings

settings = get_settings()
client = TestClient(app)

def test_health_check():
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert data["index_size"] > 0

def test_search_basic():
    # Generate random query vector
    query_vector = np.random.randn(settings.VECTOR_DIMENSION).tolist()
    
    response = client.post("/api/v1/search", json={
        "query_vector": query_vector,
        "top_k": 5
    })
    
    assert response.status_code == 200
    data = response.json()
    assert "results" in data
    assert len(data["results"]) <= 5
    assert data["query_time_ms"] < 100  # Sub-100ms requirement

def test_search_with_filters():
    query_vector = np.random.randn(settings.VECTOR_DIMENSION).tolist()
    
    response = client.post("/api/v1/search", json={
        "query_vector": query_vector,
        "top_k": 5,
        "filters": [
            {
                "field": "category",
                "operator": "eq",
                "value": "tech"
            }
        ]
    })
    
    assert response.status_code == 200
    data = response.json()
    
    # Verify all results match filter
    for result in data["results"]:
        assert result["metadata"]["category"] == "tech"

def test_cache_hit():
    query_vector = np.random.randn(settings.VECTOR_DIMENSION).tolist()
    
    # First request (cache miss)
    response1 = client.post("/api/v1/search", json={
        "query_vector": query_vector,
        "top_k": 5,
        "use_cache": True
    })
    data1 = response1.json()
    assert data1["cache_hit"] == False
    
    # Second request (cache hit)
    response2 = client.post("/api/v1/search", json={
        "query_vector": query_vector,
        "top_k": 5,
        "use_cache": True
    })
    data2 = response2.json()
    assert data2["cache_hit"] == True
    assert data2["query_time_ms"] < data1["query_time_ms"]

def test_pagination():
    query_vector = np.random.randn(settings.VECTOR_DIMENSION).tolist()
    
    response = client.post("/api/v1/search", json={
        "query_vector": query_vector,
        "top_k": 20,
        "page": 2,
        "page_size": 5
    })
    
    assert response.status_code == 200
    data = response.json()
    assert data["page"] == 2
    assert data["page_size"] == 5
    assert len(data["results"]) <= 5