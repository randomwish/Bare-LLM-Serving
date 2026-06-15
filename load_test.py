# test_chat.py
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def test_chat_returns_output():
    resp = client.post("/chat", json={
        "messages": [{"role": "user", "content": "Reply with: pong"}],
        "max_tokens": 16,
    })
    assert resp.status_code == 200
    body = resp.json()
    assert "output" in body
    assert isinstance(body["output"], str)

def test_rejects_bad_payload():
    resp = client.post("/chat", json={"messages": "not a list"})
    assert resp.status_code == 422   # Pydantic validation kicks in