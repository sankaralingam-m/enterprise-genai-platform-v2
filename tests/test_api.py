import pytest
from fastapi.testclient import TestClient

from app.main import app, router

client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["message"] == (
        "Enterprise GenAI API is running"
    )


def test_health_endpoint(monkeypatch):
    async def mock_health_check():
        return {"models": []}

    monkeypatch.setattr(
        router,
        "health_check",
        mock_health_check
    )

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_models_endpoint(monkeypatch):
    async def mock_list_models():
        return [
            {"name": "llama3.2:latest"},
            {"name": "qwen2.5:7b"}
        ]

    monkeypatch.setattr(
        router,
        "list_models",
        mock_list_models
    )

    response = client.get("/models")

    assert response.status_code == 200
    assert len(response.json()["models"]) == 2


def test_generate_endpoint(monkeypatch):
    async def mock_generate(prompt, model=None):
        return {
            "model": model or "llama3.2:latest",
            "response": "This is a test response.",
            "done": True
        }

    monkeypatch.setattr(
        router,
        "generate",
        mock_generate
    )

    response = client.post(
        "/generate",
        json={
            "prompt": "Explain enterprise AI.",
            "model": "llama3.2:latest"
        }
    )

    assert response.status_code == 200
    assert response.json()["model"] == "llama3.2:latest"
    assert response.json()["response"] == (
        "This is a test response."
    )


def test_generate_rejects_empty_prompt():
    response = client.post(
        "/generate",
        json={
            "prompt": "   ",
            "model": "llama3.2:latest"
        }
    )

    assert response.status_code == 400

def test_generate_rejects_unavailable_model(monkeypatch):
    async def mock_list_models():
        return [
            {"name": "llama3.2:latest"},
            {"name": "qwen2.5:7b"}
        ]

    monkeypatch.setattr(
        router.provider,
        "list_models",
        mock_list_models
    )

    import asyncio

    with pytest.raises(ValueError, match="not available"):
        asyncio.run(
            router.generate(
                prompt="Explain enterprise AI.",
                model="unknown-model"
            )
        )
def test_generate_returns_400_for_unavailable_model(monkeypatch):
    async def mock_generate(prompt, model=None):
        raise ValueError(f"Model '{model}' is not available.")

    monkeypatch.setattr(
        router,
        "generate",
        mock_generate
    )

    response = client.post(
        "/generate",
        json={
            "prompt": "Explain enterprise AI.",
            "model": "unknown-model"
        }
    )

    assert response.status_code == 400
    assert "not available" in response.json()["detail"]        
