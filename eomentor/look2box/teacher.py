"""Decision-separated text-block privileged teacher conditioning for Look2Box."""

from __future__ import annotations

import copy
from typing import Any

SCHEMA = "eomentor_decision_separated_text_teacher"


def extract_cue_text(record: dict[str, Any]) -> str | None:
    """Extract the first verified visual cue route as a compact arrow-joined string."""
    for route in record.get("routes") or []:
        steps = [
            str(step.get("evidence", "")).strip()
            for step in (route.get("steps") or [])
            if str(step.get("evidence", "")).strip()
        ]
        if steps:
            return " -> ".join(steps)
    return None


def format_box_teacher_guidance(
    cue_text: str | None,
    target_type: str,
    ref_box_str: str,
) -> str:
    """Format the Turn-2 privileged guidance block with cues and final-view reference box."""
    tag = target_type.strip().upper()
    if tag not in ("HBB", "OBB"):
        raise ValueError(f"Unsupported target_type: {target_type}")
    cue = (cue_text or "Locate the queried target carefully.").strip()
    return (
        f"[Privileged teacher guidance — Verified visual cues: {cue}\n"
        f"Reference {tag} in final view: <answer>{ref_box_str}</answer>.]"
    )


def format_vac_obs_teacher_guidance(
    cue_text: str | None,
    coarse_box: list[int] | None,
    recommended_tile: str | None,
) -> str:
    """Format the Turn-1 VAC guidance block with coarse target region and recommended action."""
    cue = (cue_text or "Locate the queried target carefully.").strip()
    parts = [f"[Privileged teacher guidance — Verified visual cues: {cue}"]
    detail = []
    if coarse_box is not None:
        detail.append(f"Coarse target region in full image: {list(coarse_box)}.")
    if recommended_tile:
        detail.append(f"Recommended crop_zoom tile: {recommended_tile}.")
    else:
        detail.append("Recommended action: answer directly on the full image.")
    parts.append(" ".join(detail) + "]")
    return "\n".join(parts)


def append_teacher_guidance(messages: list[dict[str, Any]], guidance: str) -> list[dict[str, Any]]:
    """Return a deep copy of messages with guidance appended to the final user message."""
    cloned = copy.deepcopy(messages)
    user_indices = [i for i, m in enumerate(cloned) if m.get("role") == "user"]
    if not user_indices:
        raise ValueError("Teacher messages must contain at least one user message.")
    idx = user_indices[-1]
    content = cloned[idx].get("content", "")
    if not isinstance(content, str):
        raise ValueError("Expected string content in user message.")
    cloned[idx]["content"] = f"{content.rstrip()}\n{guidance}"
    return cloned


def build_decision_separated_teacher(
    role: str,
    turn_kind: str,
    student_messages: list[dict[str, Any]],
    *,
    cue_text: str | None = None,
    target_type: str | None = None,
    ref_box_str: str | None = None,
    coarse_box: list[int] | None = None,
    recommended_tile: str | None = None,
) -> list[dict[str, Any]] | None:
    """Build decision-separated teacher messages, or None for unprivileged Turn-1 rows."""
    if turn_kind in ("anchor_obs", "gsc_obs"):
        return None
    if turn_kind == "vac_obs":
        guidance = format_vac_obs_teacher_guidance(cue_text, coarse_box, recommended_tile)
        return append_teacher_guidance(student_messages, guidance)
    if turn_kind.endswith("box"):
        if not target_type or not ref_box_str:
            raise ValueError("Turn-2 box teacher requires target_type and ref_box_str.")
        guidance = format_box_teacher_guidance(cue_text, target_type, ref_box_str)
        return append_teacher_guidance(student_messages, guidance)
    raise ValueError(f"Unsupported Look2Box turn_kind: {turn_kind} (role={role})")
