from __future__ import annotations

import json
from collections.abc import Mapping


def json_bytes(payload: Mapping[str, object]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")


def load_json_mapping(source: bytes, label: str) -> dict[str, object]:
    def unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
        payload: dict[str, object] = {}
        for key, value in pairs:
            if key in payload:
                raise ValueError(f"duplicate {label} key: {key}")
            payload[key] = value
        return payload

    def reject_constant(value: str) -> object:
        raise ValueError(f"invalid {label} numeric constant: {value}")

    try:
        payload = json.loads(
            source.decode("utf-8"),
            object_pairs_hook=unique_pairs,
            parse_constant=reject_constant,
        )
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise ValueError(f"invalid {label} JSON") from exc
    if not isinstance(payload, dict) or not all(isinstance(key, str) for key in payload):
        raise ValueError(f"{label} must be a JSON object")
    return payload


def sha256_field(
    payload: Mapping[str, object],
    field_name: str,
    label: str,
) -> str:
    value = payload.get(field_name)
    require_sha256(value, f"{label} {field_name}")
    assert isinstance(value, str)
    return value


def require_sha256(value: object, label: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA256 digest")
