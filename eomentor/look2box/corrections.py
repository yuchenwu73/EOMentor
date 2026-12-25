"""Diagnostic routing, Pure-G4 VAC gates, and GSC geometric prefix/suffix utilities."""

from __future__ import annotations

import math
import re

from shapely.geometry import Polygon, box as shapely_box

from eomentor.crops import zoom_sizes
from eomentor.grounding.geometry import box_polygon, tile_box
from eomentor.look2box import windows

VARIANTS = ("OPSD", "OPSD_VAC", "OPSD_GSC", "FULL")
ALTERNATIVE_GRIDS = ("G4",)
PLACE_WEIGHTS = {1: 0.5, 2: 1.0, 3: 1.5, 4: 2.0}

THINK_PREFIX = "<think>\n\n</think>\n\n"
ANSWER_ENTRY = THINK_PREFIX + "<answer"
TURN_END = "<|im_end|>"


def visible_coverage(gt_px, target_type: str, view_box) -> float:
    """Compute target visibility ratio v_i = Area(b_GT ∩ w(a)) / Area(b_GT)."""
    pts = box_polygon(gt_px, target_type, strict=False)
    gt_poly = Polygon(pts)
    if not gt_poly.is_valid:
        gt_poly = gt_poly.buffer(0)
    area = float(gt_poly.area)
    if area <= 0.0:
        return 0.0
    vx0, vy0, vx1, vy1 = view_box
    view_poly = shapely_box(vx0, vy0, vx1, vy1)
    return max(0.0, min(1.0, float(gt_poly.intersection(view_poly).area) / area))


def source_balance_weight(
    source_count: int,
    median_count: float,
    *,
    gamma: float = 0.45,
    lo: float = 0.85,
    hi: float = 1.50,
) -> float:
    """Smooth inverse-size dataset weight w_d = clip((N_med / N_d)^gamma, lo, hi)."""
    if source_count <= 0 or median_count <= 0:
        return 1.0
    raw = (float(median_count) / float(source_count)) ** gamma
    return max(lo, min(hi, raw))


def route_rollout(
    vis_cov: float,
    iou: float,
    *,
    used_crop: bool,
    rel_long_edge: float = 1.0,
) -> tuple[str, float]:
    """Route a mined rollout into ('vac' | 'gsc' | 'anchor', base_sample_weight).

    - VAC: observation failure (v_i < 0.70, small-target direct miss, or bad/redundant crop).
    - GSC: sufficient visibility (v_i >= 0.70) with localization error (IoU < 0.75);
      near-pass records (0.50 <= IoU < 0.75) use gentler weight 0.85 than hard failures.
    - Anchor: accurate observation and localization (v_i >= 0.75 and IoU >= 0.72).
    """
    if vis_cov < 0.70:
        return "vac", 1.25
    if (not used_crop) and rel_long_edge <= 0.12 and iou < 0.45:
        return "vac", 1.20
    if used_crop and iou < 0.45:
        return "vac", 1.20
    if iou < 0.75:
        weight = 0.85 if iou >= 0.50 else min(1.35, 1.15 + 0.40 * (0.50 - max(0.0, iou)))
        return "gsc", round(weight, 4)
    if vis_cov >= 0.75 and iou >= 0.72:
        return "anchor", 0.85
    return "anchor", 0.70


def check_vac_transition(
    transition: str,
    *,
    vis_cov: float,
    orig_iou: float,
    new_iou: float,
    new_vis_cov: float,
    rel_long_edge: float = 1.0,
) -> bool:
    """Apply transition-specific VAC counterfactual acceptance gates."""
    if transition == "crop_to_full":
        return (vis_cov < 0.75 or orig_iou < 0.45) and new_iou >= max(0.60, orig_iou + 0.20)
    if transition == "tile_to_tile":
        return vis_cov < 0.70 and new_vis_cov >= 0.70 and new_iou >= max(0.50, orig_iou + 0.15)
    if transition == "miss_rescue":
        return vis_cov < 0.50 and new_vis_cov >= 0.88 and new_iou >= 0.50
    if transition == "full_to_crop":
        return (
            rel_long_edge <= 0.12
            and orig_iou < 0.45
            and new_vis_cov >= 0.85
            and new_iou >= max(0.65, orig_iou + 0.25)
        )
    raise ValueError(f"Unknown VAC transition: {transition}")


def action_text(region_id):
    """Serialize a Turn-1 observation decision (direct answer prefix or crop_zoom call)."""
    if region_id is None:
        return ANSWER_ENTRY
    tile_box((1000, 1000), region_id)
    return (
        THINK_PREFIX
        + "<tool_call>\n<function=crop_zoom>\n<parameter=region_id>\n"
        + region_id
        + "\n</parameter>\n</function>\n</tool_call>"
    )


def reachable(sample, crop) -> bool:
    """Return whether the target polygon lies completely inside the current view."""
    gt = windows.gt_meta(sample)
    return bool(
        gt
        and windows.contains(
            gt["points"], crop["box_px"] if crop else (0, 0, *sample["image_size"])
        )
    )


def rendered_target_scale(window, gt) -> float:
    """Measure the target's shortest edge in the pixel dimensions returned by crop_zoom."""
    x, y, u, v = window["box"]
    w, h = u - x, v - y
    _, (rw, rh), _ = zoom_sizes((w, h))
    points = gt["points"]
    lengths = [
        math.hypot(
            (points[(i + 1) % len(points)][0] - px) * rw / w,
            (points[(i + 1) % len(points)][1] - py) * rh / h,
        )
        for i, (px, py) in enumerate(points)
    ]
    return min(lengths)


def candidate_actions(sample, original):
    """Enumerate Pure-G4 VAC candidate actions (original action, full image, best legal G4 tile)."""
    result = [original, None]
    legal = [
        w
        for w in windows.legal_windows(sample)
        if w["region_id"].split("_")[0] in ALTERNATIVE_GRIDS
    ]
    if legal:
        gt = windows.gt_meta(sample)
        cx, cy = gt["center"]
        alternative = min(
            legal,
            key=lambda w: (
                -rendered_target_scale(w, gt),
                w["area"],
                ((w["box"][0] + w["box"][2]) / 2 - cx) ** 2
                + ((w["box"][1] + w["box"][3]) / 2 - cy) ** 2,
                w["region_id"],
            ),
        )["region_id"]
        result.append(alternative)
    return list(dict.fromkeys(result))


def better_action(probes, original, improvement: float = 0.05, crop_cost: float = 0.01, success_iou: float = 0.5):
    """Select the highest-utility valid counterfactual action under IoU minus crop cost."""
    eligible = [p for p in probes if p["valid"] and p["reachable"] and p["iou"] >= success_iou]
    baseline = next((p for p in probes if p["action"] == original), None)
    if not eligible or baseline is None:
        return None

    def utility(probe):
        return probe["iou"] - crop_cost * (probe["action"] is not None)

    winner = max(eligible, key=lambda p: (utility(p), p["action"] is None))
    base = utility(baseline) if baseline["valid"] else 0.0
    return winner if winner["action"] != original and utility(winner) > base + improvement else None


def action_transition(original, selected) -> str:
    """Classify the counterfactual transition between original and selected views."""
    if original is not None and selected is None:
        return "crop_to_full"
    if original is None and selected is not None:
        return "full_to_crop"
    return "tile_to_tile" if original != selected else "unchanged"


def aligned_target(student, target, kind: str, frame_size=(1000, 1000)):
    """Align OBB vertices across 8 cyclic/reversed permutations in view pixels."""
    if kind == "hbb":
        return list(target)
    if len(student) != 8 or len(target) != 8:
        raise ValueError("An oriented box must have four vertices.")
    w, h = frame_size
    if w <= 0 or h <= 0:
        raise ValueError("Invalid view dimensions.")

    def points(values):
        return [(values[i] * w / 1000, values[i + 1] * h / 1000) for i in range(0, 8, 2)]

    sp, tp = points(student), points(target)

    def order(pts):
        cx = sum(p[0] for p in pts) / 4
        cy = sum(p[1] for p in pts) / 4
        return sorted(range(4), key=lambda i: math.atan2(pts[i][1] - cy, pts[i][0] - cx))

    so, to = order(sp), order(tp)
    variants = []
    for seq in (to, list(reversed(to))):
        for start in range(4):
            assignment = seq[start:] + seq[:start]
            cost = sum(
                (sp[si][0] - tp[ti][0]) ** 2 + (sp[si][1] - tp[ti][1]) ** 2
                for si, ti in zip(so, assignment)
            )
            output = [0.0] * 8
            for si, ti in zip(so, assignment):
                output[2 * si : 2 * si + 2] = target[2 * ti : 2 * ti + 2]
            variants.append((cost, output))
    return min(variants, key=lambda x: x[0])[1]


def erroneous_field(
    student,
    target,
    kind: str,
    tolerance: float = 2.0,
    frame_size=(1000, 1000),
    relative: float = 0.05,
):
    """Return the index of the first coordinate field exceeding max(tolerance, relative * span)."""
    target = aligned_target(student, target, kind, frame_size)
    xs, ys = target[0::2], target[1::2]
    span = (max(xs) - min(xs), max(ys) - min(ys))
    axis_limits = tuple(max(tolerance, relative * extent) for extent in span)
    wrong = [i for i, (a, b) in enumerate(zip(student, target)) if abs(a - b) > axis_limits[i % 2]]
    if not wrong:
        return None
    first = wrong[0]
    return first if kind == "hbb" else first // 2 * 2


def coordinate_fields(text: str, kind: str):
    """Locate integer coordinate spans inside <hbb>...</hbb> or <obb>...</obb>."""
    answer = re.search(r"<" + kind + r">(.*?)</" + kind + r">", text, re.S)
    if not answer or text.rfind("</think>", 0, answer.start()) < 0:
        raise ValueError("Expected a closed think block followed by a bounding box.")
    numbers = list(re.finditer(r"-?\d+", answer.group(1)))
    if len(numbers) != (4 if kind == "hbb" else 8):
        raise ValueError("Incorrect number of coordinate fields.")
    return [(answer.start(1) + m.start(), answer.start(1) + m.end()) for m in numbers]


def correction_prefix(tokenizer, ids, field: int, kind: str):
    """Return the native token prefix strictly preceding the first erroneous coordinate field."""
    text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    offset = coordinate_fields(text, kind)[field][0]
    for i in range(len(ids) + 1):
        length = len(
            tokenizer.decode(ids[:i], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        )
        if length == offset:
            return ids[:i]
        if length > offset:
            break
    raise ValueError("The first erroneous field starts inside a token.")


def place_value_weights(tokenizer, prefix_ids, target_ids, kind: str):
    """Assign decimal place weights (0.5, 1.0, 1.5, 2.0) to single-digit tokens in the suffix."""
    ids = list(prefix_ids) + list(target_ids)

    def decode(part):
        return tokenizer.decode(part, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    text = decode(ids)
    spans = coordinate_fields(text, kind)
    weights = []
    for i in range(len(prefix_ids), len(ids)):
        start, end = len(decode(ids[:i])), len(decode(ids[: i + 1]))
        weight = 1.0
        if end - start == 1 and text[start].isdigit():
            for a, b in spans:
                if a <= start < b:
                    weight = PLACE_WEIGHTS.get(b - start, PLACE_WEIGHTS[4])
                    break
        weights.append(weight)
    return weights


def gt_suffix_text(text: str, kind: str, field: int, target) -> str:
    """Retain the valid coordinate prefix and replace the remaining fields with matched values."""
    spans = coordinate_fields(text, kind)
    offset = spans[field][0]
    for i in range(len(spans) - 1, field - 1, -1):
        a, b = spans[i]
        text = text[:a] + str(round(target[i])) + text[b:]
    return text[offset:]
