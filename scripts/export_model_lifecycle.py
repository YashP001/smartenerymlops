"""
Export the MLflow Model Registry state to reports/model_lifecycle.json.

The Grafana dashboard reads this file (through the API's /metrics endpoint) to
show registered versions, their evaluation results, lineage, and which version
is deployed. Run it after every register / promote / rollback:

    python scripts/export_model_lifecycle.py                      # deployed = alias "production" if set
    python scripts/export_model_lifecycle.py --deployed-version 1 # explicit selection (e.g. rollback)

What each version records (all read from MLflow, nothing is invented):
    version, run_id, stage/aliases, metrics (MAE/RMSE/R2 of the run),
    eval_dataset (run param "eval_dataset", default "validation"),
    git_commit (run tag mlflow.source.git.commit or param "git_commit"),
    dataset_md5 (run param "dataset_md5"), change (model version description),
    registered_at.

If MLflow is not available you can also write the JSON by hand in the same
format - see docs/dashboard_guide.md.
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUTPUT = os.path.join(ROOT, "reports", "model_lifecycle.json")


def build_manifest(model_name: str, deployed_version=None, deployed_alias: str = "production"):
    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    versions = []
    alias_version = None
    for mv in sorted(client.search_model_versions(f"name = '{model_name}'"), key=lambda m: int(m.version)):
        run = client.get_run(mv.run_id) if mv.run_id else None
        params = run.data.params if run else {}
        tags = run.data.tags if run else {}
        metrics = run.data.metrics if run else {}
        aliases = list(getattr(mv, "aliases", []) or [])
        if deployed_alias in aliases:
            alias_version = mv.version
        versions.append({
            "version": str(mv.version),
            "run_id": mv.run_id,
            "stage": ",".join(aliases) or (mv.current_stage if mv.current_stage not in (None, "None") else "registered"),
            "metrics": {k: metrics[k] for k in ("MAE", "RMSE", "R2") if k in metrics},
            "eval_dataset": params.get("eval_dataset", "validation"),
            "git_commit": tags.get("mlflow.source.git.commit") or params.get("git_commit"),
            "dataset_md5": params.get("dataset_md5"),
            "change": mv.description or params.get("change"),
            "registered_at": datetime.fromtimestamp(mv.creation_timestamp / 1000, tz=timezone.utc).isoformat(),
        })
    return {
        "model_name": model_name,
        "deployed_version": str(deployed_version) if deployed_version is not None else alias_version,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "versions": versions,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-name", default="smart-home-energy-advisor")
    parser.add_argument("--deployed-version", help="Version selected for deployment (overrides alias)")
    parser.add_argument("--deployed-alias", default="production", help="Registry alias marking the deployed version")
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    manifest = build_manifest(args.model_name, args.deployed_version, args.deployed_alias)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    tmp = args.output + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    os.replace(tmp, args.output)  # atomic: the API never reads a half-written file
    print(f"Wrote {args.output}: {len(manifest['versions'])} version(s), deployed={manifest['deployed_version']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
