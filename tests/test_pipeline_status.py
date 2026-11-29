"""
Tests for the pipeline status metrics and the extended Grafana dashboard (Person 3).

Verifies:
1. Each source (DVC files, validation report, model lifecycle manifest) is parsed correctly.
2. Missing sources emit no metric family (no fabricated values -> dashboard shows NO DATA YET).
3. Validation status maps to passed / warnings / failed.
4. /metrics exposes readiness and pipeline metrics.
5. Evidently report endpoints serve only drift reports inside the reports directory.
6. The dashboard covers every pipeline stage and declares explicit empty states.
"""

import json
import os

import pytest
from fastapi.testclient import TestClient
from prometheus_client import CollectorRegistry, generate_latest

from src.monitoring.pipeline_status import (
    VALIDATION_FAILED,
    VALIDATION_PASSED,
    VALIDATION_WARNINGS,
    PipelineStatusCollector,
    read_dataset_versions,
    read_model_lifecycle,
    read_validation_status,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DASHBOARD = os.path.join(ROOT, "monitoring", "grafana", "dashboards", "smart-home-energy-advisor.json")

MANIFEST = {
    "model_name": "smart-home-energy-advisor",
    "deployed_version": "2",
    "versions": [
        {"version": "1", "run_id": "aaaaaaaa1111", "stage": "archived", "git_commit": "abc1234def",
         "dataset_md5": "f5cb0263f4f6", "change": "baseline", "eval_dataset": "validation",
         "metrics": {"MAE": 0.0712, "RMSE": 0.1423, "R2": 0.3397}, "registered_at": "2026-11-20T10:00:00+00:00"},
        {"version": "2", "run_id": "bbbbbbbb2222", "stage": "production", "git_commit": "def5678abc",
         "dataset_md5": "f5cb0263f4f6", "change": "tuned learning rate", "eval_dataset": "validation",
         "metrics": {"MAE": 0.0705, "RMSE": 0.1430, "R2": 0.3401}},
    ],
}


def _expose(collector) -> str:
    registry = CollectorRegistry()
    registry.register(collector)
    return generate_latest(registry).decode()


def _write(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return str(path)


@pytest.fixture
def sources(tmp_path):
    dvc_dir = tmp_path / "raw"
    dvc_dir.mkdir()
    (dvc_dir / "data.csv.dvc").write_text(
        "outs:\n- md5: f5cb0263f4f61a416c0b0403d17ecfa7\n  size: 10\n  hash: md5\n  path: data.csv\n"
    )
    validation = _write(tmp_path / "validation.json", {
        "metadata": {"timestamp": "2026-10-31T20:39:23", "total_rows": 100},
        "status": {"all_passed": False, "has_critical_errors": False, "has_anomalies": True},
        "checks": {"a": {"passed": True}, "b": {"passed": False}, "c": {"passed": True}},
    })
    manifest = _write(tmp_path / "lifecycle.json", MANIFEST)
    return str(dvc_dir), validation, manifest


class TestReaders:
    def test_dataset_versions(self, sources):
        versions = read_dataset_versions(sources[0])
        assert versions == [{"dataset": "data.csv", "md5": "f5cb0263"}]

    def test_validation_warnings(self, sources):
        result = read_validation_status(sources[1])
        assert result["status"] == VALIDATION_WARNINGS
        assert result["checks_total"] == 3
        assert result["checks_failed"] == 1
        assert result["rows"] == 100

    @pytest.mark.parametrize("status,expected", [
        ({"all_passed": True, "has_critical_errors": False}, VALIDATION_PASSED),
        ({"all_passed": False, "has_critical_errors": True}, VALIDATION_FAILED),
    ])
    def test_validation_codes(self, tmp_path, status, expected):
        path = _write(tmp_path / "v.json", {"status": status, "checks": {}})
        assert read_validation_status(path)["status"] == expected

    def test_missing_sources_return_nothing(self, tmp_path):
        assert read_dataset_versions(str(tmp_path / "nope")) == []
        assert read_validation_status(str(tmp_path / "nope.json")) is None
        assert read_model_lifecycle(str(tmp_path / "nope.json")) is None

    def test_malformed_manifest_ignored(self, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text("{not json")
        assert read_model_lifecycle(str(path)) is None


class TestCollector:
    def test_full_exposition(self, sources):
        text = _expose(PipelineStatusCollector(*sources))
        assert 'energy_advisor_dataset_version_info{dataset="data.csv",md5="f5cb0263"} 1.0' in text
        assert "energy_advisor_data_validation_status 1.0" in text
        assert "energy_advisor_registered_model_versions 2.0" in text
        assert 'energy_advisor_model_evaluation{version="1",metric="MAE",eval_dataset="validation"} 0.0712' in text
        assert 'energy_advisor_deployed_model_info{version="2",run_id="bbbbbbbb"} 1.0' in text
        assert 'version="2"' in text and 'change="tuned learning rate"' in text
        assert "energy_advisor_build_info" in text

    def test_no_sources_no_fabricated_values(self, tmp_path):
        missing = str(tmp_path / "missing")
        text = _expose(PipelineStatusCollector(missing, missing + ".json", missing + ".json"))
        for name in [
            "energy_advisor_dataset_version_info{",
            "energy_advisor_data_validation_status ",
            "energy_advisor_registered_model_versions ",
            "energy_advisor_model_evaluation{",
            "energy_advisor_deployed_model_info{",
        ]:
            assert name not in text
        assert "energy_advisor_build_info" in text  # always present: describes the running process

    def test_rollback_reflected_without_restart(self, sources):
        collector = PipelineStatusCollector(*sources)
        assert 'energy_advisor_deployed_model_info{version="2",run_id="bbbbbbbb"}' in _expose(collector)
        _write(sources[2], {**MANIFEST, "deployed_version": "1"})
        assert 'energy_advisor_deployed_model_info{version="1",run_id="aaaaaaaa"}' in _expose(collector)


class TestApiEndpoints:
    def test_metrics_exposes_readiness(self):
        with TestClient(__import__("api.main", fromlist=["app"]).app) as client:
            body = client.get("/metrics").text
        assert "energy_advisor_service_ready" in body
        assert "energy_advisor_model_loaded" in body
        assert "energy_advisor_build_info" in body

    def test_drift_reports(self, tmp_path, monkeypatch):
        from api.main import app
        (tmp_path / "drift").mkdir()
        (tmp_path / "drift" / "drift_report_sensor_drift.html").write_text("<html>report</html>")
        (tmp_path / "secret.txt").write_text("nope")
        monkeypatch.setenv("DRIFT_REPORTS_DIR", str(tmp_path))
        client = TestClient(app)
        listing = client.get("/reports/drift").json()
        assert listing["count"] == 1
        assert client.get("/reports/drift/latest").text == "<html>report</html>"
        assert client.get("/reports/drift/file/drift/drift_report_sensor_drift.html").status_code == 200
        assert client.get("/reports/drift/file/secret.txt").status_code == 404
        assert client.get("/reports/drift/file/../../etc/passwd").status_code == 404

    def test_drift_reports_empty(self, tmp_path, monkeypatch):
        from api.main import app
        monkeypatch.setenv("DRIFT_REPORTS_DIR", str(tmp_path))
        assert TestClient(app).get("/reports/drift/latest").status_code == 404


class TestDashboard:
    @pytest.fixture
    def dash(self):
        with open(DASHBOARD, encoding="utf-8") as f:
            return json.load(f)

    def test_every_pipeline_stage_present(self, dash):
        titles = [p.get("title", "") for p in dash["panels"]]
        for stage in ["1. Data version", "2. Data validation", "3. Training", "4. Model registry",
                      "5. Deployed model", "6. Monitoring freshness"]:
            assert any(t.startswith(stage) for t in titles), stage
        for title in ["Model comparison (same evaluation dataset)", "Registered versions & lineage",
                      "API reachable", "Service readiness", "CI status (GitHub Actions)", "Quick links"]:
            assert title in titles

    def test_explicit_empty_states(self, dash):
        for p in dash["panels"]:
            if p["type"] in ("stat", "gauge", "bargauge", "table"):
                assert p["fieldConfig"]["defaults"].get("noValue"), p["title"]

    def test_unique_ids_and_links(self, dash):
        ids = [p["id"] for p in dash["panels"]]
        assert len(ids) == len(set(ids))
        urls = " ".join(link["url"] for link in dash["links"])
        assert "localhost:5000" in urls and "/reports/drift/latest" in urls
