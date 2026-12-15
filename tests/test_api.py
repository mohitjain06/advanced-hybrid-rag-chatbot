from fastapi.testclient import TestClient
from unittest.mock import patch
import pytest

from app.main import app


@pytest.fixture
def client():
    with patch("app.main.initialize_rag", return_value={"dummy": True}), \
         patch("app.main.answer_question", return_value={
             "answer": "Mock answer",
             "sources": [
                 {
                     "citation": "Source 1",
                     "source": "test.pdf",
                     "page": 1,
                     "chunk_number": 1
                 }
             ]
         }):
        with TestClient(app) as test_client:
            yield test_client


def test_home(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["message"] == "Advanced RAG API is running"


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_chat(client):
    response = client.post("/chat", json={"question": "What is AI?"})
    assert response.status_code == 200
    assert response.json()["answer"] == "Mock answer"
    assert response.json()["question"] == "What is AI?"


def test_chat_invalid_request(client):
    response = client.post("/chat", json={})
    assert response.status_code == 422