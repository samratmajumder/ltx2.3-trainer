from __future__ import annotations

from fastapi.testclient import TestClient

from ltxstudio.config import load_config
from ltxstudio.main import create_app


def main() -> None:
    config = load_config("config.example.yaml")
    app = create_app(config)
    client = TestClient(app)
    assert client.get("/api/bootstrap").status_code == 200
    assert client.get("/api/system").status_code == 401
    login = client.post("/api/login", json={"password": config.password})
    assert login.status_code == 200
    assert client.get("/api/system").status_code == 200
    assert client.get("/api/presets").status_code == 200
    print("smoke test passed")


if __name__ == "__main__":
    main()
