"""Web 界面 FastAPI 应用的测试。"""

from __future__ import annotations

from fastapi.testclient import TestClient

from tidequant.web.app import create_app


def test_health_reports_checks():
    client = TestClient(create_app())
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert isinstance(body["checks"], list)
    assert {"name", "ok", "detail"} <= set(body["checks"][0])
    assert isinstance(body["ok"], bool)
