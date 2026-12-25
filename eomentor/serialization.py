"""Canonical JSON and SHA-256 primitives shared by grounding and evaluation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def canonical_json(value):
    """Use one key order and encoding so identical metadata hashes identically across processes."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def file_sha(path):
    """Hash the file in chunks so verifying model shards does not load them into memory."""
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def reject_constant(value):
    raise ValueError(f"Non-finite JSON number: {value}")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def strict_json(text):
    """Reject duplicate fields and non-finite numbers before interpreting model or manifest data."""
    return json.loads(text, parse_constant=reject_constant, object_pairs_hook=unique_object)
