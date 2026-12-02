"""End-to-end tests: start the real ASGI server with uvicorn and call it over HTTP."""

import socket
import subprocess
import sys
import time

import pytest
import requests


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(scope="module")
def server(root):
    port = _free_port()
    process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "docqa.api:app", "--app-dir", str(root / "src"),
         "--port", str(port), "--log-level", "warning"],
        cwd=root,
    )
    base = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            if requests.get(f"{base}/health", timeout=0.5).ok:
                break
        except requests.ConnectionError:
            time.sleep(0.1)
    else:
        process.kill()
        pytest.fail("server did not start")
    yield base
    process.terminate()
    process.wait(timeout=10)


def test_health(server):
    body = requests.get(f"{server}/health", timeout=5).json()
    assert body["status"] == "ok"
    assert body["chunks"] > 0


def test_ask_returns_cited_answer(server):
    body = requests.post(f"{server}/ask", json={"question": "Combien coûte la livraison express ?"}, timeout=5).json()
    assert body["answered"] is True
    assert "60 MAD" in body["answer"]
    assert body["citations"][0]["source"] == "livraison_fr.md"


def test_ask_validates_input(server):
    assert requests.post(f"{server}/ask", json={}, timeout=5).status_code == 422
    assert requests.post(f"{server}/ask", data="not json", timeout=5).status_code == 400


def test_upload_then_ask(server):
    content = "# Parking\n\nLe parking du siège compte 40 places réservées aux salariés.".encode()
    response = requests.post(f"{server}/documents", files={"file": ("parking_fr.md", content)}, timeout=5)
    assert response.status_code == 201
    sources = [d["source"] for d in requests.get(f"{server}/documents", timeout=5).json()["documents"]]
    assert "parking_fr.md" in sources
    body = requests.post(f"{server}/ask", json={"question": "Combien de places de parking pour les salariés ?"}, timeout=5).json()
    assert body["answered"] and "40 places" in body["answer"]


def test_upload_rejects_unsupported_type(server):
    response = requests.post(f"{server}/documents", files={"file": ("x.exe", b"MZ")}, timeout=5)
    assert response.status_code == 415
