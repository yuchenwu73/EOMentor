"""Strict JSON, atomic metadata writes, and content hashes for evaluation artifacts."""
from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

from eomentor.serialization import (
    canonical_json as canonical_json,
)
from eomentor.serialization import (
    digest,
    file_sha,
    strict_json,
)
from eomentor.serialization import (
    reject_constant as reject_constant,
)
from eomentor.serialization import (
    unique_object as unique_object,
)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            # A truncated final line can be an interrupted write; accepting it would change the resumed sample set.
            if not line.endswith("\n"):
                raise ValueError(f"{path}:{line_number} has an incomplete line.")
            if not line.strip():
                raise ValueError(f"{path}:{line_number} is blank.")
            row = strict_json(line)
            if not isinstance(row, dict):
                raise TypeError(f"{path}:{line_number} must be a JSON object.")
            yield row


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def utc_now():
    return datetime.now(UTC).isoformat()


def implementation_digest():
    """Hash every evaluator module so a backend or scoring change invalidates the run fingerprint."""
    package = Path(__file__).resolve().parents[1]
    sources = [
        package / "crops.py",
        package / "serialization.py",
        *(package / "grounding").glob("*.py"),
        *(package / "evaluation").glob("*.py"),
    ]
    return digest({path.relative_to(package).as_posix(): file_sha(path) for path in sources})
