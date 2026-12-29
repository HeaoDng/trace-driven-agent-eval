"""Local-file adapter converting a single Langfuse JSON export to Trace JSON.

Supported offline input formats:
- Langfuse UI trace download JSON (trace-<traceId>.json): {"trace": {...}, "observations": [...], "scores": [...]}
- Langfuse Observations API v2 page JSON: {"data": [...], "meta": {...}}

This module uses stdlib only, performs no network calls, reads no credentials,
and never infers task success (Trace.passed) from Langfuse level, statusMessage,
output, or scores.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .io import read_json, redact_value
from .schema import Event, Trace

_MIN_UTC = datetime.min.replace(tzinfo=timezone.utc)

_OBSERVATION_TYPE_MAP: dict[str, tuple[str, str]] = {
    "TOOL": ("tool.call", "tool"),
    "GENERATION": ("model.generation", "prompt"),
    "RETRIEVER": ("context.retrieval", "context"),
}

_LEVEL_OUTCOMES: dict[str, str] = {
    "ERROR": "error",
    "WARNING": "warning",
    "DEFAULT": "ok",
    "DEBUG": "ok",
}


def _non_empty_str(value: Any) -> str | None:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped:
            return value
    return None


def _first_non_empty(observations: list[dict[str, Any]], key: str) -> str | None:
    for obs in observations:
        found = _non_empty_str(obs.get(key))
        if found is not None:
            return found
    return None


def _parse_start_time(raw: Any) -> tuple[int, datetime]:
    if not isinstance(raw, str) or not raw.strip():
        return 1, _MIN_UTC
    text = raw.strip()
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return 1, _MIN_UTC
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    else:
        parsed = parsed.astimezone(timezone.utc)
    return 0, parsed


def _parent_depths(observations: list[dict[str, Any]]) -> dict[str, int]:
    parent_by_id: dict[str, str | None] = {}
    for obs in observations:
        obs_id = obs["id"]
        raw_parent = obs.get("parentObservationId")
        parent_by_id[obs_id] = raw_parent if isinstance(raw_parent, str) and raw_parent else None

    depths: dict[str, int] = {}

    def _depth(obs_id: str, visiting: set[str]) -> int:
        if obs_id in depths:
            return depths[obs_id]
        if obs_id in visiting:
            return 0
        parent_id = parent_by_id.get(obs_id)
        if not parent_id or parent_id not in parent_by_id:
            depths[obs_id] = 0
            return 0
        visiting.add(obs_id)
        value = _depth(parent_id, visiting) + 1
        visiting.remove(obs_id)
        depths[obs_id] = value
        return value

    for obs_id in parent_by_id:
        _depth(obs_id, set())
    return depths


def _validate_observation(obs: Any, index: int) -> dict[str, Any]:
    if not isinstance(obs, dict):
        raise ValueError(f"Langfuse observation at index {index} must be a JSON object")
    obs_id = _non_empty_str(obs.get("id"))
    if not obs_id:
        raise ValueError(f"Langfuse observation at index {index} is missing a non-empty 'id'")
    parent = obs.get("parentObservationId")
    if parent is not None and not isinstance(parent, str):
        raise ValueError(f"Langfuse observation {obs_id!r} has non-string 'parentObservationId'")
    return obs


def _sort_observations(raw_observations: list[Any]) -> list[dict[str, Any]]:
    validated = [_validate_observation(item, idx) for idx, item in enumerate(raw_observations)]
    depths = _parent_depths(validated)
    indexed = list(enumerate(validated))
    indexed.sort(
        key=lambda pair: (
            *_parse_start_time(pair[1].get("startTime")),
            depths.get(pair[1]["id"], 0),
            pair[0],
            pair[1]["id"],
        )
    )
    return [obs for _, obs in indexed]


def _extract_usage_details(obs: dict[str, Any]) -> dict[str, Any]:
    usage_details = obs.get("usageDetails")
    if isinstance(usage_details, dict) and usage_details:
        return dict(usage_details)
    usage = obs.get("usage")
    if isinstance(usage, dict) and usage:
        return dict(usage)
    if isinstance(usage_details, dict):
        return dict(usage_details)
    if isinstance(usage, dict):
        return dict(usage)
    return {}


def _extract_event_usage(usage_details: dict[str, Any]) -> dict[str, int]:
    return {
        str(k): int(v)
        for k, v in usage_details.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    }


def _map_outcome(level: str | None) -> str:
    if not level:
        return "ok"
    upper = level.upper()
    if upper in _LEVEL_OUTCOMES:
        return _LEVEL_OUTCOMES[upper]
    return level.lower()


def _observation_to_event(obs: dict[str, Any], seq: int) -> Event:
    obs_id = obs["id"]
    raw_parent = obs.get("parentObservationId")
    parent_id = raw_parent if isinstance(raw_parent, str) and raw_parent else None
    langfuse_type = _non_empty_str(obs.get("type")) or "EVENT"
    upper_type = langfuse_type.upper()
    event_type, event_source = _OBSERVATION_TYPE_MAP.get(
        upper_type, (f"langfuse.{langfuse_type.lower()}", "langfuse")
    )
    obs_name = obs.get("name") if isinstance(obs.get("name"), str) else None
    level = _non_empty_str(obs.get("level"))
    status_message = obs.get("statusMessage") if isinstance(obs.get("statusMessage"), str) else None
    obs_meta_raw = obs.get("metadata")
    obs_metadata: Any
    if isinstance(obs_meta_raw, dict):
        obs_metadata = dict(obs_meta_raw)
    elif obs_meta_raw is not None:
        obs_metadata = obs_meta_raw
    else:
        obs_metadata = {}

    model = _non_empty_str(obs.get("model")) or _non_empty_str(obs.get("providedModelName"))
    provided_model_name = _non_empty_str(obs.get("providedModelName"))
    usage_details = _extract_usage_details(obs)
    event_usage = _extract_event_usage(usage_details)

    payload: dict[str, Any] = {
        "langfuse_type": langfuse_type,
        "langfuse_name": obs_name,
        "input": obs.get("input"),
        "output": obs.get("output"),
        "metadata": obs_metadata,
        "status": {
            "level": level,
            "status_message": status_message,
        },
        "model": model,
        "usage_details": usage_details,
    }
    if upper_type == "TOOL" and obs_name:
        payload["tool"] = obs_name
    if provided_model_name and provided_model_name != model:
        payload["provided_model_name"] = provided_model_name
    if obs.get("modelParameters") is not None:
        payload["model_parameters"] = obs["modelParameters"]
    if obs.get("costDetails") is not None:
        payload["cost_details"] = obs["costDetails"]
    if _non_empty_str(obs.get("endTime")):
        payload["end_time"] = obs["endTime"]
    if _non_empty_str(obs.get("completionStartTime")):
        payload["completion_start_time"] = obs["completionStartTime"]
    if obs.get("latency") is not None:
        payload["latency"] = obs["latency"]
    if obs.get("timeToFirstToken") is not None:
        payload["time_to_first_token"] = obs["timeToFirstToken"]

    return Event(
        seq=seq,
        event_id=obs_id,
        parent_event_id=parent_id,
        type=event_type,
        source=event_source,
        payload=payload,
        outcome=_map_outcome(level),
        usage=event_usage,
        timestamp=_non_empty_str(obs.get("startTime")),
    )


def _merge_tags(observations: list[dict[str, Any]]) -> list[str]:
    merged: list[str] = []
    for obs in observations:
        tags = obs.get("tags")
        if not isinstance(tags, list):
            continue
        for tag in tags:
            if isinstance(tag, str) and tag not in merged:
                merged.append(tag)
    return merged


def _derive_agent_version(
    *,
    explicit_version: str | None,
    trace_obj: dict[str, Any] | None,
    observations: list[dict[str, Any]],
) -> str:
    if explicit_version is not None:
        stripped = explicit_version.strip()
        if not stripped:
            raise ValueError("agent_version override must be a non-empty string")
        return stripped
    candidates: list[str | None] = []
    if trace_obj is not None:
        candidates.append(_non_empty_str(trace_obj.get("release")))
        candidates.append(_non_empty_str(trace_obj.get("version")))
    candidates.append(_first_non_empty(observations, "release"))
    candidates.append(_first_non_empty(observations, "version"))
    for candidate in candidates:
        if candidate is not None:
            return candidate
    raise ValueError(
        "Cannot derive agent_version from Langfuse export (missing release/version); provide --agent-version"
    )


def convert_langfuse_export(
    data: Any,
    *,
    task_id: str,
    agent_version: str | None = None,
    passed: bool | None = None,
    trial_index: int = 0,
    redact: bool = True,
) -> Trace:
    """Convert a parsed Langfuse UI trace export or Observations API v2 page into a Trace."""
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError("task_id must be a non-empty string")
    if passed is not None and not isinstance(passed, bool):
        raise ValueError("passed must be a bool or None")
    if isinstance(trial_index, bool) or not isinstance(trial_index, int):
        raise ValueError("trial_index must be an int")
    if not isinstance(data, dict):
        raise ValueError("Langfuse export must be a JSON object")

    clean_task_id = task_id.strip()

    if isinstance(data.get("observations"), list) and isinstance(data.get("trace"), dict):
        export_format = "ui_trace_json"
        trace_obj: dict[str, Any] | None = data["trace"]
        raw_observations = data["observations"]
        raw_scores = data.get("scores")
        if raw_scores is not None and not isinstance(raw_scores, list):
            raise ValueError("Langfuse UI export 'scores' must be a list when present")
        page_meta: dict[str, Any] | None = None
    elif isinstance(data.get("data"), list) and isinstance(data.get("meta"), dict):
        export_format = "observations_api_v2"
        trace_obj = None
        raw_observations = data["data"]
        if not raw_observations:
            raise ValueError("Langfuse Observations API v2 export contains no observations")
        raw_scores = None
        page_meta = dict(data["meta"])
        cursor = page_meta.get("cursor")
        if cursor is not None and not (isinstance(cursor, str) and not cursor.strip()):
            raise ValueError(
                f"Incomplete Langfuse Observations API v2 export: meta.cursor is non-empty ({cursor!r}), "
                "indicating more pages remain. Combine all pages into one 'data' array with an absent or "
                "null final 'meta.cursor', or use the full Langfuse UI trace export (trace-<traceId>.json)."
            )
    else:
        raise ValueError(
            "Unsupported Langfuse export shape; expected UI trace JSON "
            "({'trace': {...}, 'observations': [...]}) or Observations API v2 page "
            "({'data': [...], 'meta': {...}})"
        )

    observations = _sort_observations(raw_observations)
    obs_trace_ids = sorted(
        {tid for tid in (_non_empty_str(obs.get("traceId")) for obs in observations) if tid is not None}
    )

    if trace_obj is not None:
        raw_trace_id = _non_empty_str(trace_obj.get("id"))
        if raw_trace_id and any(tid != raw_trace_id for tid in obs_trace_ids):
            raise ValueError(
                f"Langfuse UI export trace.id {raw_trace_id!r} disagrees with observation traceIds: {obs_trace_ids}"
            )
        if not raw_trace_id and len(obs_trace_ids) > 1:
            raise ValueError(
                f"Expected a single-trace Langfuse export, found multiple traceIds: {obs_trace_ids}"
            )
        trace_id = raw_trace_id or (obs_trace_ids[0] if obs_trace_ids else "")
    else:
        if len(obs_trace_ids) > 1:
            raise ValueError(
                f"Expected a single-trace Langfuse export, found multiple traceIds: {obs_trace_ids}"
            )
        trace_id = obs_trace_ids[0] if obs_trace_ids else ""

    resolved_version = _derive_agent_version(
        explicit_version=agent_version,
        trace_obj=trace_obj,
        observations=observations,
    )

    if trace_obj is not None:
        session_id = _non_empty_str(trace_obj.get("sessionId")) or _first_non_empty(observations, "sessionId")
        trace_name = _non_empty_str(trace_obj.get("name")) or _first_non_empty(observations, "traceName")
        release = _non_empty_str(trace_obj.get("release")) or _first_non_empty(observations, "release")
        version = _non_empty_str(trace_obj.get("version")) or _first_non_empty(observations, "version")
        user_id = _non_empty_str(trace_obj.get("userId")) or _first_non_empty(observations, "userId")
        environment = _non_empty_str(trace_obj.get("environment")) or _first_non_empty(observations, "environment")
        raw_tags = trace_obj.get("tags")
        tags = list(raw_tags) if isinstance(raw_tags, list) else _merge_tags(observations)
        final_state = {"output": trace_obj["output"]} if trace_obj.get("output") is not None else {}
    else:
        session_id = _first_non_empty(observations, "sessionId")
        trace_name = _first_non_empty(observations, "traceName")
        release = _first_non_empty(observations, "release")
        version = _first_non_empty(observations, "version")
        user_id = _first_non_empty(observations, "userId")
        environment = _first_non_empty(observations, "environment")
        tags = _merge_tags(observations)
        final_state = {}

    events = [_observation_to_event(obs, seq) for seq, obs in enumerate(observations, start=1)]

    environment_config: dict[str, Any] = {"source": "langfuse"}
    if environment:
        environment_config["environment"] = environment

    langfuse_meta: dict[str, Any] = {
        "export_format": export_format,
        "observation_count": len(events),
    }
    if trace_name is not None:
        langfuse_meta["trace_name"] = trace_name
    if release is not None:
        langfuse_meta["release"] = release
    if version is not None:
        langfuse_meta["version"] = version
    if tags:
        langfuse_meta["tags"] = tags
    if user_id is not None:
        langfuse_meta["user_id"] = user_id
    if environment is not None:
        langfuse_meta["environment"] = environment
    if trace_obj is not None:
        if trace_obj.get("timestamp") is not None:
            langfuse_meta["trace_timestamp"] = trace_obj["timestamp"]
        if trace_obj.get("input") is not None:
            langfuse_meta["trace_input"] = trace_obj["input"]
        if trace_obj.get("output") is not None:
            langfuse_meta["trace_output"] = trace_obj["output"]
        if trace_obj.get("metadata") is not None:
            langfuse_meta["trace_metadata"] = trace_obj["metadata"]
        if raw_scores is not None:
            langfuse_meta["scores"] = raw_scores
    if page_meta is not None:
        langfuse_meta["meta"] = page_meta

    trace = Trace(
        trace_id=trace_id,
        session_id=session_id,
        task_id=clean_task_id,
        agent_version=resolved_version,
        trial_index=trial_index,
        passed=passed,
        error=None,
        environment_config=environment_config,
        events=events,
        final_state=final_state,
        metadata={"langfuse": langfuse_meta},
    )
    if redact:
        return Trace.from_dict(redact_value(trace.to_dict()))
    return trace


def load_langfuse_trace(
    path: str | Path,
    *,
    task_id: str,
    agent_version: str | None = None,
    passed: bool | None = None,
    trial_index: int = 0,
    redact: bool = True,
) -> Trace:
    """Read a local Langfuse export JSON file and convert it into a normalized Trace."""
    data = read_json(path)
    return convert_langfuse_export(
        data,
        task_id=task_id,
        agent_version=agent_version,
        passed=passed,
        trial_index=trial_index,
        redact=redact,
    )
