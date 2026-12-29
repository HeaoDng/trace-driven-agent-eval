"""JSON/JSONL I/O with UTF-8 BOM tolerance and basic secret redaction."""

from __future__ import annotations

import json
import re
from codecs import BOM_UTF8
from pathlib import Path
from typing import Any

from .schema import ChangeManifest, RunResult, Trace

REDACTED = "[REDACTED]"

_SECRET_NAME_BODY = (
    r"api[-_]?key|bearer|authorization|access[-_]?token|refresh[-_]?token|"
    r"id[-_]?token|auth[-_]?token|token|password|passwd|pwd|client[-_]?secret|"
    r"secret[-_]?key|access[-_]?key|private[-_]?key|secret|credential"
)

_SECRET_KEY_RE = re.compile(rf"(?i)(?:^|[-_])(?:{_SECRET_NAME_BODY})(?:$|[-_])|password|passwd|secret|api[-_]?key|bearer")
_EMAIL_KEY_RE = re.compile(r"(?i)(?:^|[-_])e?mail(?:$|[-_])")
_PHONE_KEY_RE = re.compile(r"(?i)(?:^|[-_])(?:phone|mobile|tel|telephone)(?:$|[-_])")
_ID_CARD_KEY_RE = re.compile(r"(?i)(?:^|[-_])(?:id[-_]?card|identity[-_]?no|national[-_]?id)(?:$|[-_])")
_CARD_KEY_RE = re.compile(r"(?i)(?:^|[-_])(?:card[-_]?number|card[-_]?no|bank[-_]?account)(?:$|[-_])")

_REDACTED_EMAIL = "[REDACTED_EMAIL]"
_REDACTED_PHONE = "[REDACTED_PHONE]"
_REDACTED_ID_CARD = "[REDACTED_ID_CARD]"
_REDACTED_CARD = "[REDACTED_CARD]"

_BEARER_RE = re.compile(r"(?i)((?:bearer|basic)\s+)([A-Za-z0-9._~+/=-]{6,})")
_KNOWN_KEY_RE = re.compile(
    r"\b(sk-[A-Za-z0-9_-]{8,}|ghp_[A-Za-z0-9]{8,}|gho_[A-Za-z0-9]{8,}|"
    r"AKIA[0-9A-Z]{12,}|AIza[0-9A-Za-z_-]{12,}|xox[baprs]-[A-Za-z0-9-]{8,})\b"
)
_FLAG_SECRET_RE = re.compile(
    rf"(?i)(--?(?:{_SECRET_NAME_BODY})(?:[= ]+))(\"[^\"]*\"|'[^']*'|\S+)"
)
_KV_SECRET_RE = re.compile(
    rf"(?i)(\"?(?:{_SECRET_NAME_BODY})\"?\s*[:=]\s*)(\"[^\"]*\"|'[^']*'|\[REDACTED\]|[^\s,}}\]]+)"
)
_EMAIL_TEXT_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_CN_ID_CARD_RE = re.compile(
    r"(?<![\dA-Za-z_])[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?![\dA-Za-z_])"
)
_CN_MOBILE_RE = re.compile(r"(?<![\dA-Za-z_])1[3-9]\d{9}(?![\dA-Za-z_])")
_CARD_TEXT_RE = re.compile(r"(?<![\dA-Za-z_-])\d(?:[ -]?\d){12,18}(?![\dA-Za-z_-])")


def _strip_quotes(raw: str) -> str:
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"'):
        return raw[1:-1]
    return raw


def _is_secret_key(key: str) -> bool:
    return bool(_SECRET_KEY_RE.search(key))


def _mask_card_match(match: re.Match[str]) -> str:
    raw = match.group(0)
    digits = "".join(ch for ch in raw if ch.isdigit())
    return _REDACTED_CARD if 13 <= len(digits) <= 19 else raw


def redact_text(text: str) -> str:
    """Mask common credential and PII patterns inside free text. Idempotent."""
    if not text:
        return text
    cleaned = _BEARER_RE.sub(lambda m: f"{m.group(1)}{REDACTED}", text)
    cleaned = _KNOWN_KEY_RE.sub(REDACTED, cleaned)
    cleaned = _FLAG_SECRET_RE.sub(lambda m: f"{m.group(1)}{REDACTED}", cleaned)

    def _kv_replace(match: re.Match[str]) -> str:
        prefix, raw_val = match.group(1), match.group(2)
        unquoted = _strip_quotes(raw_val)
        if unquoted == REDACTED or not unquoted or unquoted.lower() in ("bearer", "basic"):
            return match.group(0)
        if raw_val.startswith('"') and raw_val.endswith('"'):
            return f'{prefix}"{REDACTED}"'
        if raw_val.startswith("'") and raw_val.endswith("'"):
            return f"{prefix}'{REDACTED}'"
        return f"{prefix}{REDACTED}"

    cleaned = _KV_SECRET_RE.sub(_kv_replace, cleaned)
    cleaned = _EMAIL_TEXT_RE.sub(_REDACTED_EMAIL, cleaned)
    cleaned = _CN_ID_CARD_RE.sub(_REDACTED_ID_CARD, cleaned)
    cleaned = _CN_MOBILE_RE.sub(_REDACTED_PHONE, cleaned)
    cleaned = _CARD_TEXT_RE.sub(_mask_card_match, cleaned)
    return cleaned


_NUMERIC_NON_SECRET_KEYS: frozenset[str] = frozenset({"time_to_first_token"})


def _redact_key_value(key: str, val: Any) -> Any:
    if val in (None, "", [], {}):
        return val
    if (
        key.lower() in _NUMERIC_NON_SECRET_KEYS
        and isinstance(val, (int, float))
        and not isinstance(val, bool)
    ):
        return val
    if _is_secret_key(key):
        return REDACTED
    if _EMAIL_KEY_RE.search(key):
        return _REDACTED_EMAIL
    if _PHONE_KEY_RE.search(key):
        return _REDACTED_PHONE
    if _ID_CARD_KEY_RE.search(key):
        return _REDACTED_ID_CARD
    if _CARD_KEY_RE.search(key):
        return _REDACTED_CARD
    return redact_value(val)


def redact_value(value: Any) -> Any:
    """Recursively redact secret/PII-bearing dict keys and string credential patterns."""
    if isinstance(value, str):
        stripped = value.strip()
        if (stripped.startswith("{") and stripped.endswith("}")) or (
            stripped.startswith("[") and stripped.endswith("]")
        ):
            try:
                parsed = json.loads(value)
            except json.JSONDecodeError:
                return redact_text(value)
            return json.dumps(redact_value(parsed), ensure_ascii=False, sort_keys=True)
        return redact_text(value)
    if isinstance(value, list):
        return [redact_value(item) for item in value]
    if isinstance(value, tuple):
        return [redact_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _redact_key_value(str(key), val) for key, val in value.items()}
    return value


def _check_regular_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if not path.is_file():
        raise ValueError(f"Not a regular file: {path}")


def read_json(path: str | Path) -> Any:
    """Read a JSON file while stripping an optional UTF-8 BOM."""
    file_path = Path(path)
    _check_regular_file(file_path)
    raw = file_path.read_bytes().removeprefix(BOM_UTF8)
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON in {file_path}: {exc}") from exc


def read_jsonl(path: str | Path) -> list[Any]:
    """Read a JSONL file while tolerating a leading UTF-8 BOM and blank lines."""
    file_path = Path(path)
    _check_regular_file(file_path)
    records: list[Any] = []
    with file_path.open("rb") as handle:
        for lineno, row in enumerate(handle, 1):
            if lineno == 1:
                row = row.removeprefix(BOM_UTF8)
            if not row.strip():
                continue
            try:
                text = row.decode("utf-8")
                records.append(json.loads(text))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid JSONL in {file_path} at line {lineno}: {exc}") from exc
    return records


def read_json_or_jsonl(path: str | Path) -> list[Any]:
    """Load either a JSONL file, a JSON list, or a single JSON object as a list."""
    file_path = Path(path)
    if file_path.suffix.lower() == ".jsonl":
        return read_jsonl(file_path)
    data = read_json(file_path)
    if isinstance(data, list):
        return data
    return [data]


def write_json(path: str | Path, data: Any, *, redact: bool = False) -> Path:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    payload = redact_value(data) if redact else data
    content = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    file_path.write_text(content, encoding="utf-8", newline="\n")
    return file_path


def append_jsonl(path: str | Path, record: Any, *, redact: bool = False) -> Path:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    payload = redact_value(record) if redact else record
    line = json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n"
    with file_path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(line)
    return file_path


def load_trace(path: str | Path) -> Trace:
    data = read_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"Trace file must contain a JSON object: {path}")
    return Trace.from_dict(data)


def load_manifest(path: str | Path) -> ChangeManifest:
    data = read_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"ChangeManifest file must contain a JSON object: {path}")
    return ChangeManifest.from_dict(data)


def load_run_results(path: str | Path) -> list[RunResult]:
    records = read_json_or_jsonl(path)
    results: list[RunResult] = []
    for idx, item in enumerate(records):
        if not isinstance(item, dict):
            raise ValueError(f"RunResult record {idx} in {path} must be a JSON object")
        results.append(RunResult.from_dict(item))
    return results
