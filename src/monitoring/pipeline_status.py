"""
Pipeline status metrics for the MLOps dashboard (Person 3 deliverable).

Exposes the state of every pipeline stage that is not already covered by the
monitoring collector, so Grafana can show one end-to-end view:

    data -> validation -> training -> registry -> deployment -> monitoring

Sources are plain files read at scrape time, so changes made by teammates
(new validation report, new model version, promotion, rollback) appear on the
dashboard within one Prometheus scrape, without restarting the API.

| Stage       | Source file (env var to override)                                  |
|-------------|--------------------------------------------------------------------|
| Data        | data/raw/*.dvc                         (PIPELINE_DVC_DIR)          |
| Validation  | reports/data_validation_report.json    (PIPELINE_VALIDATION_REPORT)|
| Training /  | reports/model_lifecycle.json           (MODEL_LIFECYCLE_PATH)      |
| Registry    |   written by scripts/export_model_lifecycle.py                     |
| Deployment  | model_lifecycle.json "deployed_version" + APP_GIT_COMMIT env       |

Zero fabrication policy (same as MonitoringMetricsCollector): when a source is
missing or unreadable the corresponding metric family is simply not emitted,
so Grafana shows "No data yet" instead of a misleading zero.
"""

import glob
import json
import os
import re
from datetime import datetime
from typing import Any, Dict, List, Optional

from prometheus_client.core import GaugeMetricFamily

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Validation status codes used by the Grafana value mappings.
VALIDATION_FAILED = 0
VALIDATION_WARNINGS = 1
VALIDATION_PASSED = 2

# Metric names used for model comparison; anything else in the manifest is ignored
# to keep label cardinality bounded.
EVALUATION_METRICS = ("MAE", "RMSE", "R2")

_MD5_RE = re.compile(r"md5:\s*([0-9a-fA-F]{32})")
_PATH_RE = re.compile(r"path:\s*(.+)")


def _path(env_var: str, *default_parts: str) -> str:
    return os.getenv(env_var) or os.path.join(_PROJECT_ROOT, *default_parts)


def _read_json(path: str) -> Optional[Dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _to_unix(value: Any) -> Optional[float]:
    """Parse an ISO-8601 string (or a number) into a Unix timestamp."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        text = str(value).replace("Z", "+00:00")
        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        return None


def _short(value: Any, length: int = 8) -> str:
    text = str(value or "unknown")
    return text[:length] if text != "unknown" else text


# ─── Source readers (pure functions, easy to unit test) ──────────────

def read_dataset_versions(dvc_dir: Optional[str] = None) -> List[Dict[str, str]]:
    """Return [{dataset, md5}] for every DVC-tracked file in dvc_dir."""
    directory = dvc_dir or _path("PIPELINE_DVC_DIR", "data", "raw")
    versions = []
    for dvc_file in sorted(glob.glob(os.path.join(directory, "*.dvc"))):
        try:
            with open(dvc_file, "r", encoding="utf-8") as f:
                text = f.read()
        except OSError:
            continue
        md5 = _MD5_RE.search(text)
        name = _PATH_RE.search(text)
        if md5:
            versions.append({
                "dataset": (name.group(1).strip() if name else os.path.basename(dvc_file)[:-4]),
                "md5": md5.group(1)[:8],
            })
    return versions


def read_validation_status(report_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Summarise the data validation report into a status code and counts."""
    report = _read_json(report_path or _path("PIPELINE_VALIDATION_REPORT", "reports", "data_validation_report.json"))
    if report is None:
        return None
    status = report.get("status", {})
    checks = report.get("checks", {})
    failed_checks = sum(1 for c in checks.values() if isinstance(c, dict) and c.get("passed") is False)
    if status.get("has_critical_errors"):
        code = VALIDATION_FAILED
    elif status.get("all_passed"):
        code = VALIDATION_PASSED
    else:
        code = VALIDATION_WARNINGS
    return {
        "status": code,
        "checks_total": len(checks),
        "checks_failed": failed_checks,
        "rows": report.get("metadata", {}).get("total_rows"),
        "timestamp": _to_unix(report.get("metadata", {}).get("timestamp")),
    }


def read_model_lifecycle(manifest_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Load the model lifecycle manifest written by scripts/export_model_lifecycle.py."""
    manifest = _read_json(manifest_path or _path("MODEL_LIFECYCLE_PATH", "reports", "model_lifecycle.json"))
    if manifest is None or not isinstance(manifest.get("versions"), list):
        return None
    return manifest


# ─── Prometheus collector ────────────────────────────────────────────

class PipelineStatusCollector:
    """Custom collector exposing data, validation, registry and deployment state."""

    def __init__(
        self,
        dvc_dir: Optional[str] = None,
        validation_report: Optional[str] = None,
        lifecycle_manifest: Optional[str] = None,
    ):
        self.dvc_dir = dvc_dir
        self.validation_report = validation_report
        self.lifecycle_manifest = lifecycle_manifest

    def collect(self):
        yield from self._collect_build_info()
        try:
            yield from self._collect_data()
        except Exception:
            pass
        try:
            yield from self._collect_validation()
        except Exception:
            pass
        try:
            yield from self._collect_models()
        except Exception:
            pass

    # Deployment / code revision -------------------------------------------------
    def _collect_build_info(self):
        info = GaugeMetricFamily(
            "energy_advisor_build_info",
            "Code revision and app version of the running API (always 1).",
            labels=["git_commit", "app_version"],
        )
        info.add_metric([_short(os.getenv("APP_GIT_COMMIT"), 7), os.getenv("APP_VERSION", "1.0.0")], 1)
        yield info

    # Data version ---------------------------------------------------------------
    def _collect_data(self):
        versions = read_dataset_versions(self.dvc_dir)
        if not versions:
            return
        metric = GaugeMetricFamily(
            "energy_advisor_dataset_version_info",
            "DVC-tracked dataset and its content hash (first 8 chars of md5). Always 1.",
            labels=["dataset", "md5"],
        )
        for v in versions:
            metric.add_metric([v["dataset"], v["md5"]], 1)
        yield metric

    # Data validation ------------------------------------------------------------
    def _collect_validation(self):
        result = read_validation_status(self.validation_report)
        if result is None:
            return
        status = GaugeMetricFamily(
            "energy_advisor_data_validation_status",
            "Latest data validation result: 2=passed, 1=passed with warnings, 0=failed.",
        )
        status.add_metric([], result["status"])
        yield status
        for name, key, description in [
            ("data_validation_checks_total", "checks_total", "Number of validation checks in the latest report."),
            ("data_validation_checks_failed", "checks_failed", "Number of validation checks that did not pass."),
            ("data_validation_rows", "rows", "Rows validated in the latest report."),
            ("data_validation_timestamp_seconds", "timestamp", "Unix time the latest validation report was produced."),
        ]:
            if result.get(key) is not None:
                metric = GaugeMetricFamily(f"energy_advisor_{name}", description)
                metric.add_metric([], float(result[key]))
                yield metric

    # Training, registry and deployment -----------------------------------------
    def _collect_models(self):
        manifest = read_model_lifecycle(self.lifecycle_manifest)
        if manifest is None:
            return
        versions = [v for v in manifest["versions"] if isinstance(v, dict) and v.get("version") is not None]

        registered = GaugeMetricFamily(
            "energy_advisor_registered_model_versions",
            "Number of model versions in the registry.",
        )
        registered.add_metric([], len(versions))
        yield registered

        info = GaugeMetricFamily(
            "energy_advisor_model_version_info",
            "Registered model version with its lineage. Always 1.",
            labels=["version", "run_id", "stage", "git_commit", "dataset_md5", "change"],
        )
        evaluation = GaugeMetricFamily(
            "energy_advisor_model_evaluation",
            "Offline evaluation metric of a model version on the shared evaluation dataset.",
            labels=["version", "metric", "eval_dataset"],
        )
        trained_at = GaugeMetricFamily(
            "energy_advisor_model_registered_timestamp_seconds",
            "Unix time a model version was registered.",
            labels=["version"],
        )
        has_eval = has_time = False
        for v in versions:
            version = str(v["version"])
            info.add_metric([
                version,
                _short(v.get("run_id")),
                str(v.get("stage") or "none"),
                _short(v.get("git_commit"), 7),
                _short(v.get("dataset_md5")),
                str(v.get("change") or "")[:80],
            ], 1)
            metrics = v.get("metrics") or {}
            for name in EVALUATION_METRICS:
                if isinstance(metrics.get(name), (int, float)):
                    evaluation.add_metric([version, name, str(v.get("eval_dataset") or "unknown")], float(metrics[name]))
                    has_eval = True
            ts = _to_unix(v.get("registered_at"))
            if ts is not None:
                trained_at.add_metric([version], ts)
                has_time = True
        yield info
        if has_eval:
            yield evaluation
        if has_time:
            yield trained_at

        deployed = manifest.get("deployed_version")
        if deployed is not None:
            match = next((v for v in versions if str(v["version"]) == str(deployed)), {})
            dep = GaugeMetricFamily(
                "energy_advisor_deployed_model_info",
                "Model version currently selected for deployment. Always 1.",
                labels=["version", "run_id"],
            )
            dep.add_metric([str(deployed), _short(match.get("run_id"))], 1)
            yield dep
