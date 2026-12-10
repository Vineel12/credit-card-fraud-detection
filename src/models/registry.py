"""Model registry: which model version is active, and the history of changes.

The registry is one JSON file next to the models (`models/registry.json`):

    {"active": "v2.1", "events": [{"time": ..., "action": "activate", "version": "v2.1", ...}]}

The API serves the active version and re-checks the file every
MODEL_RELOAD_INTERVAL seconds, so changing it switches models without a
restart. Without a registry file, MODEL_VERSION decides.

CLI:
    python -m src.models.registry list
    python -m src.models.registry activate v2.0 --reason "roll back"
"""

import argparse
import json
import os
import tempfile
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Dict, List

REGISTRY_FILE = "registry.json"
MAX_EVENTS = 500


class UnknownModelVersion(ValueError):
    """The requested version has no model files."""


class ModelRegistry:
    def __init__(self, models_dir: Path):
        self.models_dir = Path(models_dir)
        self.path = self.models_dir / REGISTRY_FILE
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- reading

    def read(self) -> Dict[str, Any]:
        if not self.path.exists():
            return {"active": None, "events": []}
        with open(self.path, encoding="utf-8") as f:
            data = json.load(f)
        return {"active": data.get("active"), "events": data.get("events", [])}

    def active_version(self, default: str | None = None) -> str | None:
        return self.read()["active"] or default

    def has_version(self, version: str) -> bool:
        return (self.models_dir / f"model_{version}.json").exists() or (
            self.models_dir / f"model_{version}.joblib"
        ).exists()

    def available_versions(self) -> List[Dict[str, Any]]:
        """Every version with model files, newest first, with its headline test metrics."""
        versions = []
        for metadata_path in self.models_dir.glob("metadata_*.json"):
            version = metadata_path.stem.removeprefix("metadata_")
            if not self.has_version(version):
                continue
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                metadata = {}
            test = metadata.get("training_metrics", {}).get("test", {})
            versions.append(
                {
                    "version": version,
                    "format": metadata.get("format", "legacy-joblib"),
                    "threshold": metadata.get("fraud_threshold"),
                    "calibration": (metadata.get("calibration") or {}).get("method", "none"),
                    "split_strategy": metadata.get("training_metrics", {}).get("split_strategy"),
                    "test_metrics": {k: test.get(k) for k in ("pr_auc", "roc_auc", "precision", "recall")}
                    if test
                    else None,
                    "modified": datetime.fromtimestamp(metadata_path.stat().st_mtime, UTC).isoformat(),
                }
            )
        return sorted(versions, key=lambda v: v["modified"], reverse=True)

    # ---------------------------------------------------------------- writing

    def set_active(self, version: str, by: str = "unknown", reason: str | None = None) -> Dict[str, Any]:
        if not self.has_version(version):
            raise UnknownModelVersion(version)
        with self._lock:
            data = self.read()
            previous = data["active"]
            data["active"] = version
            self._append(
                data,
                {"action": "activate", "version": version, "previous": previous, "by": by, "reason": reason},
            )
            self._write(data)
        return data

    def record_event(self, action: str, version: str, by: str = "unknown", **details: Any) -> None:
        """Log something that doesn't change the active version (e.g. a rejected candidate)."""
        with self._lock:
            data = self.read()
            self._append(data, {"action": action, "version": version, "by": by, **details})
            self._write(data)

    @staticmethod
    def _append(data: Dict[str, Any], event: Dict[str, Any]) -> None:
        data["events"] = [*data["events"], {"time": datetime.now(UTC).isoformat(), **event}][-MAX_EVENTS:]

    def _write(self, data: Dict[str, Any]) -> None:
        """Atomic write: readers never see a half-written file."""
        self.models_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.models_dir, prefix=".registry-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise


def main() -> None:
    from ..utils.config import Config

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--models-dir", type=Path, default=Config().models_dir)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="show versions and the active one")
    activate = sub.add_parser("activate", help="make a version active (running APIs pick it up)")
    activate.add_argument("version")
    activate.add_argument("--reason")
    activate.add_argument("--by", default=os.environ.get("USERNAME") or os.environ.get("USER") or "cli")
    args = parser.parse_args()

    registry = ModelRegistry(args.models_dir)
    if args.command == "activate":
        try:
            registry.set_active(args.version, by=args.by, reason=args.reason)
        except UnknownModelVersion:
            raise SystemExit(f"No model files for version {args.version!r} in {args.models_dir}") from None
        print(f"Active version is now {args.version}. Running APIs switch within MODEL_RELOAD_INTERVAL.")
        return

    state = registry.read()
    print(f"Active: {state['active'] or '(no registry yet - MODEL_VERSION decides)'}")
    for v in registry.available_versions():
        m = v["test_metrics"] or {}
        marker = "*" if v["version"] == state["active"] else " "
        pr = f"{m['pr_auc']:.3f}" if m.get("pr_auc") is not None else "  -  "
        print(
            f" {marker} {v['version']:<14} PR-AUC {pr}  threshold {v['threshold']}  calibration {v['calibration']}"
        )
    for e in state["events"][-5:]:
        print(
            f"   {e['time'][:19]}  {e['action']:<18} {e['version']:<12} by {e.get('by')}  {e.get('reason') or ''}"
        )


if __name__ == "__main__":
    main()
