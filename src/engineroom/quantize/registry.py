"""MLflow 3.18 SQLite adapter registry client and deterministic summary exporter."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def register_adapter_in_mlflow(
    *,
    adapter_name: str,
    adapter_dir: Path,
    base_model: str,
    sha256: str,
    tracking_db: Path = Path("deploy/registry/mlflow.db"),
    summary_path: Path = Path("deploy/registry/registry_summary.json"),
) -> dict[str, Any]:
    """Log adapter artifacts and immutable SHA-256 tags into MLflow 3.18 SQLite registry."""
    import mlflow

    tracking_db.parent.mkdir(parents=True, exist_ok=True)
    tracking_uri = f"sqlite:///{tracking_db.resolve().as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("engineroom-adapters")

    with mlflow.start_run(run_name=f"register-{adapter_name}") as run:
        mlflow.log_params(
            {
                "adapter_name": adapter_name,
                "base_model": base_model,
                "sha256": sha256,
            }
        )
        mlflow.set_tags(
            {
                "engineroom.adapter.sha256": sha256,
                "engineroom.promotion_gate": "AdapterRollout-only",
            }
        )
        if adapter_dir.exists():
            manifest = adapter_dir / "adapter_manifest.json"
            if manifest.exists():
                mlflow.log_artifact(str(manifest), artifact_path="manifests")

    existing: dict[str, Any] = {"adapters": {}}
    if summary_path.exists():
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
    existing.setdefault("adapters", {})
    existing["adapters"][adapter_name] = {
        "name": adapter_name,
        "base_model": base_model,
        "sha256": sha256,
        "mlflow_run_id": run.info.run_id,
        "promotion_policy": "controller-only",
        "registered_at": datetime.now(UTC).isoformat(),
    }
    summary_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return existing["adapters"][adapter_name]
