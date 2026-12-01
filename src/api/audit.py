"""Append-only audit log of predictions (one JSON object per line)."""

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


class AuditLogger:
    """Writes prediction records to a JSON-lines file.

    Each line is a complete record, so the file can be tailed, shipped to a
    log store, or loaded with ``pandas.read_json(path, lines=True)``.
    """

    def __init__(self, path: Path, enabled: bool = True):
        self.path = path
        self.enabled = enabled
        self._lock = threading.Lock()
        if enabled:
            path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: Dict[str, Any]) -> None:
        self.write_many([record])

    def write_many(self, records: List[Dict[str, Any]]) -> None:
        if not self.enabled or not records:
            return
        logged_at = datetime.now(timezone.utc).isoformat()
        lines = "".join(
            json.dumps({"logged_at": logged_at, **record}, default=str) + "\n" for record in records
        )
        try:
            with self._lock, open(self.path, "a", encoding="utf-8") as f:
                f.write(lines)
        except OSError:
            # Never fail a prediction because the audit log is unavailable.
            logger.exception("Failed to write audit record", extra={"audit_path": str(self.path)})
