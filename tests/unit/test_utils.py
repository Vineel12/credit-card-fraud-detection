import json
import logging

import pytest
from pydantic import ValidationError

from src.api.audit import AuditLogger
from src.utils.config import Config
from src.utils.logging import JsonFormatter, RequestIdFilter, request_id_var, setup_logging

# --- Config ----------------------------------------------------------------


def test_config_reads_environment(monkeypatch):
    monkeypatch.setenv("MODEL_VERSION", "v7")
    monkeypatch.setenv("CORS_ORIGINS", "https://a.example, https://b.example")
    monkeypatch.setenv("LOG_LEVEL", "debug")
    monkeypatch.setenv("API_KEY", "s3cret")
    config = Config(_env_file=None)
    assert config.model_version == "v7"
    assert config.cors_origins == ["https://a.example", "https://b.example"]
    assert config.log_level == "DEBUG"
    assert config.api_key.get_secret_value() == "s3cret"
    assert "s3cret" not in repr(config)


def test_config_rejects_bad_values():
    with pytest.raises(ValidationError):
        Config(_env_file=None, test_size=0.6, val_size=0.5)
    with pytest.raises(ValidationError):
        Config(_env_file=None, fraud_threshold=1.5)
    with pytest.raises(ValidationError):
        Config(_env_file=None, log_format="xml")


def test_config_audit_path_default(tmp_path):
    config = Config(_env_file=None, logs_dir=tmp_path)
    assert config.resolved_audit_log_path == tmp_path / "audit.jsonl"
    custom = Config(_env_file=None, audit_log_path=tmp_path / "x.jsonl")
    assert custom.resolved_audit_log_path == tmp_path / "x.jsonl"


def test_ensure_dirs(tmp_path):
    config = Config(
        _env_file=None, data_dir=tmp_path / "d", models_dir=tmp_path / "m", logs_dir=tmp_path / "l"
    )
    config.ensure_dirs()
    assert all((tmp_path / name).is_dir() for name in "dml")


# --- Logging ---------------------------------------------------------------


def _record(msg="hello", **extra):
    record = logging.LogRecord("test.logger", logging.INFO, __file__, 1, msg, None, None)
    for key, value in extra.items():
        setattr(record, key, value)
    RequestIdFilter().filter(record)
    return record


def test_json_formatter_includes_request_id_and_extras():
    token = request_id_var.set("req-42")
    try:
        line = JsonFormatter().format(_record(duration_ms=12.5))
    finally:
        request_id_var.reset(token)
    entry = json.loads(line)
    assert entry["message"] == "hello"
    assert entry["request_id"] == "req-42"
    assert entry["duration_ms"] == 12.5
    assert entry["level"] == "INFO"


def test_json_formatter_includes_exception():
    try:
        raise ValueError("boom")
    except ValueError:
        import sys

        record = _record()
        record.exc_info = sys.exc_info()
    assert "ValueError: boom" in json.loads(JsonFormatter().format(record))["exception"]


def test_setup_logging_is_idempotent(tmp_path):
    root = logging.getLogger()
    before = len(root.handlers)
    setup_logging("INFO", "json", tmp_path / "app.log")
    setup_logging("WARNING", "text", tmp_path / "app.log")
    ours = [h for h in root.handlers if getattr(h, "_fraud_detection_handler", False)]
    assert len(ours) == 2  # one stream + one file, not four
    assert root.level == logging.WARNING
    setup_logging("INFO", "text")  # leave a sane state for other tests
    assert len(root.handlers) <= before + 2


# --- Audit -----------------------------------------------------------------


def test_audit_logger_appends_json_lines(tmp_path):
    audit = AuditLogger(tmp_path / "audit" / "a.jsonl")
    audit.write({"event": "one"})
    audit.write_many([{"event": "two"}, {"event": "three"}])
    lines = [json.loads(line) for line in (tmp_path / "audit" / "a.jsonl").read_text().splitlines()]
    assert [line["event"] for line in lines] == ["one", "two", "three"]
    assert all("logged_at" in line for line in lines)


def test_audit_failure_does_not_raise(tmp_path, caplog):
    audit = AuditLogger(tmp_path / "a.jsonl")
    audit.path = tmp_path  # a directory: opening it for append fails
    with caplog.at_level(logging.ERROR):
        audit.write({"event": "x"})
    assert "Failed to write audit record" in caplog.text


def test_disabled_audit_logger_writes_nothing(tmp_path):
    AuditLogger(tmp_path / "a.jsonl", enabled=False).write({"event": "x"})
    assert not (tmp_path / "a.jsonl").exists()
