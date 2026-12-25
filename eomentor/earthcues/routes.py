"""Visual-cue categories, ordered evidence steps and verification gates."""

import math
import re


ROUTE_SCHEMA_VERSION = "cue-route-v2"

VERIFIED_STAGE = "verified_v2"

MIN_RELOCATION_IOU = 0.5

CUES_ALL = ["appearance", "location", "scale_shape", "relation", "axis_orientation"]

SCOPE_ORDER = {"global": 0, "region": 1, "object": 2}

NEAR_SQUARE = 1.15

MAX_EVIDENCE_CHARS = 120

LEAK_PATTERNS = [
    re.compile(r"\d"),
    re.compile(r"[°º]"),
    re.compile(r"\b(?:x|y)\s*(?:coordinate\s*)?(?:[:=]|equals?)", re.I),
    re.compile(r"\b(?:zero|four|five|six|seven|eight|nine|ten|eleven|twelve)\b", re.I),
    re.compile(
        r"\b(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)\s+"
        r"(?:row|column|object|target|building|ship|vessel|vehicle|aircraft|roof|court)\b",
        re.I,
    ),
    re.compile(r"\b(?:one|a)\s+(?:half|quarter|third|fourth)\b", re.I),
    re.compile(r"\b(?:quarter|third|fourth)\s+(?:of|from|across|along)\b", re.I),
    re.compile(r"\bo['’]?clock\b", re.I),
    re.compile(r"\bdegrees?\b", re.I),
    re.compile(r"\b\d+(\.\d+)?\s*(px|pixel|pixels|m|meter|metres|degree|deg|%)", re.I),
    re.compile(r"\bred\s+(box|bbox|outline|border|frame|marker|marking)\b", re.I),
    re.compile(r"\b(marker|highlighted|annotat\w*|bounding box|the box\b)", re.I),
    re.compile(
        r"\bmarked\b(?=.{0,40}\b(?:box|bbox|rectangle|quadrilateral|polygon|"
        r"outline|border|frame)\b)",
        re.I,
    ),
    re.compile(r"\b(coordinate|ratio of|aspect ratio of)\b.*\d", re.I),
]


# Allow ordinary counts of one to three objects while checking for leaked coordinate hints.
def leak_reason(text):
    scrubbed = text
    for pattern in LEAK_PATTERNS:
        if pattern.search(scrubbed):
            return pattern.pattern[:48]
    return None


def edge_ratio(poly):
    e = [math.dist(poly[i], poly[(i + 1) % 4]) for i in range(4)]
    return max(e) / max(min(e), 1e-6)


# Orientation is defined only for sufficiently elongated oriented boxes.
def cue_whitelist(rec, is_obb):
    if not is_obb or edge_ratio(rec["poly"]) < NEAR_SQUARE:
        return [c for c in CUES_ALL if c != "axis_orientation"]
    return CUES_ALL


# Return the reason a route failed validation, or None if it passed.
def validate_steps(steps, whitelist, anchor=None):
    if not isinstance(steps, list) or not 1 <= len(steps) <= 2:
        return "bad_step_count"
    cues, last_scope = set(), -1
    for i, s in enumerate(steps):
        if not isinstance(s, dict):
            return "bad_step_type"
        scope, cue = s.get("scope"), s.get("cue")
        ev, act = s.get("evidence"), s.get("action")
        if scope not in SCOPE_ORDER or SCOPE_ORDER[scope] < last_scope:
            return "scope_not_monotonic"
        last_scope = SCOPE_ORDER[scope]
        if cue not in whitelist:
            return "illegal_cue"
        if cue in cues:
            return "duplicate_cue"
        cues.add(cue)
        if not isinstance(ev, str) or not 0 < len(ev.strip()) <= MAX_EVIDENCE_CHARS:
            return "bad_evidence"
        if act != ("emit" if i == len(steps) - 1 else "observe"):
            return "bad_action"
        leak = leak_reason(ev)
        if leak:
            return "leak:" + leak
    if anchor is not None and steps[-1].get("cue") != anchor:
        return "anchor_mismatch"
    return None


def normalize_routes(rec, allow_legacy=False):
    if isinstance(rec.get("routes"), list) and rec["routes"]:
        return rec["routes"]
    r = rec.get("route")
    if allow_legacy and isinstance(r, list) and r:
        return [{"anchor": r[-1]["cue"], "steps": r}]
    return []


def verified_routes(rec):
    """Return cue routes that passed semantic verification and target relocation."""
    if rec.get("schema_version") != ROUTE_SCHEMA_VERSION:
        raise ValueError("wrong_schema_version")
    if rec.get("provenance", {}).get("stage") != VERIFIED_STAGE:
        raise ValueError("wrong_stage")
    if rec.get("training_eligible") is not True:
        raise ValueError("not_training_eligible")
    routes = rec.get("routes")
    if not isinstance(routes, list) or not routes:
        raise ValueError("no_verified_routes")
    whitelist = rec.get("cue_whitelist")
    if not isinstance(whitelist, list) or not whitelist:
        raise ValueError("missing_cue_whitelist")
    for route in routes:
        if (
            route.get("verified") is not True
            or route.get("semantic_verified") is not True
        ):
            raise ValueError("route_without_verification")
        if route.get("relocation_metric") == "point_in_gt_polygon":
            point = route.get("pred_point_norm1000")
            if route.get("relocation_hit") is not True:
                raise ValueError("route_without_relocation_match")
            if (
                not isinstance(point, list)
                or len(point) != 2
                or not all(
                    isinstance(v, (int, float))
                    and not isinstance(v, bool)
                    and 0 <= v <= 1000
                    for v in point
                )
            ):
                raise ValueError("bad_relocation_point")
        else:
            iou = route.get("relocation_iou")
            if (
                not isinstance(iou, (int, float))
                or isinstance(iou, bool)
                or iou < MIN_RELOCATION_IOU
            ):
                raise ValueError("route_without_relocation_match")
            box = route.get("pred_hbb_norm1000")
            if (
                not isinstance(box, list)
                or len(box) != 4
                or not all(
                    isinstance(v, (int, float))
                    and not isinstance(v, bool)
                    and 0 <= v <= 1000
                    for v in box
                )
            ):
                raise ValueError("bad_relocation_box")
        err = validate_steps(route.get("steps"), whitelist, anchor=route.get("anchor"))
        if err:
            raise ValueError("invalid_verified_route:" + err)
    for item in rec.get("inapplicable") or []:
        if item.get("verified") is not True:
            raise ValueError("unverified_inapplicable_claim")
    return routes
