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


def test_reports_serves_existing_html(tmp_path):
    runs = tmp_path / "runs"
    (runs / "r1").mkdir(parents=True)
    (runs / "r1" / "report.html").write_text("<html>ok</html>", encoding="utf-8")
    client = TestClient(create_app(jobs_dir=tmp_path / "jobs", runs_root=runs))
    resp = client.get("/reports/r1/report.html")
    assert resp.status_code == 200
    assert "ok" in resp.text


def test_reports_missing_returns_404(tmp_path):
    client = TestClient(create_app(jobs_dir=tmp_path / "jobs", runs_root=tmp_path / "runs"))
    assert client.get("/reports/nope/report.html").status_code == 404


def test_serves_built_frontend_when_out_exists(tmp_path):
    out = tmp_path / "web" / "out"
    out.mkdir(parents=True)
    (out / "index.html").write_text("<html>spa</html>", encoding="utf-8")
    client = TestClient(create_app(jobs_dir=tmp_path / "jobs", runs_root=tmp_path / "runs", frontend_dir=out))
    resp = client.get("/")
    assert resp.status_code == 200
    assert "spa" in resp.text


def test_api_still_works_when_frontend_mounted(tmp_path):
    """前端挂在 / 上，不能吃掉 /api 与 /reports。"""
    out = tmp_path / "web" / "out"
    out.mkdir(parents=True)
    (out / "index.html").write_text("<html>spa</html>", encoding="utf-8")
    runs = tmp_path / "runs"
    (runs / "r1").mkdir(parents=True)
    (runs / "r1" / "report.html").write_text("<html>ok</html>", encoding="utf-8")
    client = TestClient(create_app(jobs_dir=tmp_path / "jobs", runs_root=runs, frontend_dir=out))
    assert client.get("/api/health").status_code == 200
    assert client.get("/reports/r1/report.html").status_code == 200
