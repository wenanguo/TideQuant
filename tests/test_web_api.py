"""Web API 路由的测试。"""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from tidequant.web.app import create_app


def _client(tmp_path):
    runs = tmp_path / "runs"
    (runs / "20260101-000000-expA").mkdir(parents=True)
    (runs / "20260101-000000-expA" / "summary.json").write_text(
        json.dumps(
            {
                "run_id": "20260101-000000-expA",
                "experiment": "expA",
                "config": {"data": {"provider_uri": "~/pit", "universe": "csi300"}},
                "portfolio": {"annualized_return": 0.32, "information_ratio": 1.4},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "a.yaml").write_text("data:\n  provider_uri: ~/pit\n  universe: csi300\n", encoding="utf-8")
    return TestClient(create_app(jobs_dir=tmp_path / "jobs", runs_root=runs, configs_dir=tmp_path / "configs"))


def test_configs_lists_yaml_files(tmp_path):
    body = _client(tmp_path).get("/api/configs").json()
    assert [c["name"] for c in body] == ["a.yaml"]
    assert body[0]["universe"] == "csi300"


def test_experiments_filter_by_kind(tmp_path):
    client = _client(tmp_path)
    assert len(client.get("/api/experiments").json()) == 1
    assert len(client.get("/api/experiments?kind=robust").json()) == 0


def test_experiment_detail_and_404(tmp_path):
    client = _client(tmp_path)
    assert client.get("/api/experiments/run/20260101-000000-expA").status_code == 200
    assert client.get("/api/experiments/run/nope").status_code == 404


def test_compare_returns_requested_entries(tmp_path):
    body = _client(tmp_path).get("/api/compare?ids=20260101-000000-expA").json()
    assert len(body["entries"]) == 1


def test_post_job_validates_kind(tmp_path):
    client = _client(tmp_path)
    resp = client.post("/api/jobs", json={"kind": "bogus", "config": "configs/a.yaml"})
    assert resp.status_code in (400, 422)


def test_post_job_rejects_unknown_config(tmp_path):
    client = _client(tmp_path)
    resp = client.post("/api/jobs", json={"kind": "run", "config": "configs/missing.yaml"})
    assert resp.status_code in (400, 404, 422)


def test_job_log_404_for_unknown_job(tmp_path):
    assert _client(tmp_path).get("/api/jobs/nope/log").status_code == 404


def test_series_run_returns_equity_points(tmp_path):
    """run 的 series 返回累计净值曲线。"""
    import pandas as pd

    runs = tmp_path / "runs"
    (runs / "r1").mkdir(parents=True)
    (runs / "r1" / "summary.json").write_text(
        json.dumps({"run_id": "r1", "experiment": "e", "portfolio": {}}), encoding="utf-8"
    )
    pd.DataFrame({"datetime": ["2020-01-02", "2020-01-03"], "return": [0.01, -0.02]}).to_csv(
        runs / "r1" / "report_normal.csv", index=False
    )
    client = TestClient(create_app(jobs_dir=tmp_path / "jobs", runs_root=runs, configs_dir=tmp_path / "configs"))
    body = client.get("/api/experiments/run/r1/series").json()
    assert body["kind"] == "equity"
    assert len(body["points"]) == 2
    # 累计净值：1.01 → 1.01 × 0.98
    assert abs(body["points"][0]["value"] - 1.01) < 1e-6
    assert abs(body["points"][1]["value"] - 1.01 * 0.98) < 1e-6


def test_series_missing_csv_returns_404(tmp_path):
    runs = tmp_path / "runs"
    (runs / "r1").mkdir(parents=True)
    (runs / "r1" / "summary.json").write_text(
        json.dumps({"run_id": "r1", "experiment": "e", "portfolio": {}}), encoding="utf-8"
    )
    client = TestClient(create_app(jobs_dir=tmp_path / "jobs", runs_root=runs, configs_dir=tmp_path / "configs"))
    assert client.get("/api/experiments/run/r1/series").status_code == 404
