"""Execute model turns, render crop views, and preserve their coordinate frames."""
from __future__ import annotations

import copy
import math
import os
import re
import time
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

from eomentor.crops import CROP_MAX_SIDE, CROP_MIN_SIDE, MAX_PIXELS, resize_zoom_crop
from eomentor.serialization import canonical_json, digest

from .geometry import box_polygon, map_to_full, tile_box
from .protocol import (
    build_request,
    parse_answer,
    parse_geobox_answer,
    parse_tool_call,
    typed_route_valid,
)


@lru_cache(maxsize=2)
def source_rgb(path, image_sha):
    """Reuse the decoded source for repeated queries with the same path and file digest."""
    from PIL import Image

    with Image.open(path) as image:
        return image.convert("RGB")


def render_crop(sample, region_id, output_dir):
    """Publish the resized crop atomically and retain its bounds in source-image pixels."""
    from PIL import Image

    region = tile_box(sample["image_size"], region_id)
    tag = digest([sample["image_path"], sample.get("image_identity"), region, CROP_MIN_SIDE, CROP_MAX_SIDE, MAX_PIXELS])[:24]
    path = Path(output_dir) / "crops" / f"{tag}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        identity = sample.get("image_identity") or {}
        crop = source_rgb(sample["image_path"], identity.get("sha256")).crop(region)
        crop, _ = resize_zoom_crop(crop, min_side=CROP_MIN_SIDE, max_side=CROP_MAX_SIDE)
        # Concurrent requests for a shared image and window converge on the same cache key. Publish only complete JPEGs.
        with NamedTemporaryFile(dir=path.parent, suffix=".jpg", delete=False) as handle:
            temporary = Path(handle.name)
            try:
                crop.save(handle, format="JPEG", quality=92)
                handle.flush()
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
    with Image.open(path) as crop:
        size = list(crop.size)
    return {"region_id": region_id, "box_px": list(region), "size_px": size, "path": str(path)}


def append_tool_result(request, text, crop):
    """Append the returned image and tell the next turn to use crop-relative coordinates."""
    request["messages"].extend([
        {"role": "assistant", "content": text},
        {"role": "tool_response", "content": canonical_json({
            "images": "<image>", "status": "success", "region_id": crop["region_id"],
            "coordinate_frame": "returned_crop_norm1000"})},
    ])
    request["images"].append(crop["path"])


def oracle_tile(sample):
    """Select a containing window using ground truth for the oracle diagnostic only."""
    if not sample.get("gt_valid", True):
        return None
    points = box_polygon(sample["gt_px"], sample["target_type"])
    left, top = min(p[0] for p in points), min(p[1] for p in points)
    right, bottom = max(p[0] for p in points), max(p[1] for p in points)
    candidates = []
    for grid in (16, 8, 4, 2):
        for row in range(grid * 2 - 1):
            for col in range(grid * 2 - 1):
                rid = f"G{grid}_R{row}_C{col}"
                x1, y1, x2, y2 = tile_box(sample["image_size"], rid)
                if x1 <= left and y1 <= top and x2 >= right and y2 >= bottom:
                    distance = ((x1 + x2 - left - right) / 2) ** 2 + ((y1 + y2 - top - bottom) / 2) ** 2
                    candidates.append(((x2 - x1) * (y2 - y1), distance, rid))
    return min(candidates)[2] if candidates else None


def predicted_tile(values, target_type, image_size, threshold=0.1, expansion=3.0):
    """Select a window from the first prediction without consulting the annotated target."""
    if not (math.isfinite(threshold) and 0 < threshold <= 1
            and math.isfinite(expansion) and expansion >= 1):
        raise ValueError("The crop threshold must be in (0, 1] and the expansion factor must be finite and at least 1.")
    width, height = image_size
    pixels = map_to_full(values, target_type, image_size)
    points = box_polygon(pixels, target_type, strict=False)
    left, top = min(p[0] for p in points), min(p[1] for p in points)
    right, bottom = max(p[0] for p in points), max(p[1] for p in points)
    dx, dy = right - left, bottom - top
    if min(dx, dy) <= 0 or max(dx, dy) / max(image_size) >= threshold:
        return None
    cx, cy = (left + right) / 2, (top + bottom) / 2
    left, right = max(0.0, cx - dx * expansion / 2), min(width, cx + dx * expansion / 2)
    top, bottom = max(0.0, cy - dy * expansion / 2), min(height, cy + dy * expansion / 2)
    for grid in (16, 8, 4, 2):

        row0 = min(2 * grid - 2, max(0, round(2 * grid * cy / height - 1)))
        col0 = min(2 * grid - 2, max(0, round(2 * grid * cx / width - 1)))
        candidates = []
        for row in range(max(0, row0 - 1), min(2 * grid - 2, row0 + 1) + 1):
            for col in range(max(0, col0 - 1), min(2 * grid - 2, col0 + 1) + 1):
                rid = f"G{grid}_R{row}_C{col}"
                x1, y1, x2, y2 = tile_box(image_size, rid)
                if x1 <= left and y1 <= top and x2 >= right and y2 >= bottom:
                    candidates.append((((x1 + x2) / 2 - cx) ** 2
                                       + ((y1 + y2) / 2 - cy) ** 2, rid))
        # The first nonempty grid is the finest one containing the expanded prediction.
        if candidates:
            return min(candidates)[1]
    return None


def predicted_crop_call(region_id, coarse_text, context="neutral"):
    if context not in {"neutral", "coarse-cue"}:
        raise ValueError("Unknown crop context policy.")
    evidence = "I will inspect the predicted region."
    if context == "coarse-cue" and typed_route_valid([{"text": coarse_text}]):
        match = re.search(r"Step 1 \(scope=(global|region|object), cue=(\w+), action=\w+\):\s*([^\n]+)", coarse_text)
        if match:
            evidence = f"Step 1 (scope={match[1]}, cue={match[2]}, action=zoom): {match[3]}"
    return (f"<think>\n{evidence}\n</think>\n<tool_call>\n"
            f"<function=crop_zoom>\n<parameter=region_id>{region_id}</parameter>\n"
            "</function>\n</tool_call>")


def predict_coarse_to_fine(samples, backend, output_dir, max_tokens, threshold, expansion, context, coarse_predictions=None):
    """Keep the full-image answer if a second pass on the proposed crop fails."""
    results = (predict_batch(samples, backend, output_dir, "full", max_tokens) if coarse_predictions is None
               else [copy.deepcopy(coarse_predictions[s["id"]]) for s in samples])
    requests, active = [], []
    start = time.monotonic()
    for index, (sample, result) in enumerate(zip(samples, results)):
        result.update(protocol="coarse-to-fine", answer_turn_index=0,
                      zoom_policy={"threshold": threshold, "expansion": expansion}, refinement_context=context)
        if result["status"] != "ok":
            continue
        region_id = predicted_tile(result["prediction_norm1000"], sample["target_type"],
                                   sample["image_size"], threshold, expansion)
        if region_id is None:
            continue
        crop = render_crop(sample, region_id, output_dir)
        forced = predicted_crop_call(region_id, result["turns"][0]["text"], context)
        request = build_request(sample, "agent")
        append_tool_result(request, forced, crop)
        result.update(crop=crop, forced_crop_call=forced)
        requests.append(request)
        active.append(index)
    if active:
        replies = backend.generate_many(requests, max_tokens)
        if len(replies) != len(active):
            raise RuntimeError("Refinement backend returned the wrong number of results.")
        for index, reply in zip(active, replies):
            result = results[index]
            result["turns"].append(reply)
            result["completion_tokens"] += reply["completion_tokens"]
            result["truncated"] = reply["finish_reason"] == "length"
            try:
                if result["truncated"]:
                    raise ValueError("refinement_length_limit")
                if parse_tool_call(reply["text"]) is not None or reply.get("tool_calls"):
                    raise ValueError("refinement_called_tool_again")
                values = parse_answer(reply["text"], result["target_type"])
            except ValueError as exc:
                result["fallback_reason"] = str(exc)
            else:
                result.update(prediction_norm1000=values, answer_turn_index=1,
                              answer_coordinate_frame="crop_norm1000")
        elapsed = (time.monotonic() - start) / len(active)
        for index in active:
            results[index]["latency_s"] += elapsed
    return results


def predict_batch(samples, backend, output_dir, protocol="full", max_tokens=1024,
                  zoom_threshold=0.1, zoom_expansion=3.0, refinement_context="neutral", coarse_predictions=None,
                  prompt_style="eomentor"):
    """Run the first observation and at most one additional generation for a valid crop request."""
    if protocol == "coarse-to-fine":
        return predict_coarse_to_fine(samples, backend, output_dir, max_tokens, zoom_threshold, zoom_expansion,
                                     refinement_context, coarse_predictions)
    requests = [build_request(sample, protocol, prompt_style) for sample in samples]
    results = []
    for sample in samples:
        results.append({"id": sample["id"], "dataset": sample["dataset"], "target_type": sample["target_type"],
                        "protocol": protocol, "status": "invalid_answer", "reason": None, "turns": [],
                        "crop": None, "prediction_norm1000": None, "completion_tokens": 0, "truncated": False,
                        "latency_s": 0.0, "answer_coordinate_frame": "full_norm1000"})
    active = []
    for index, (sample, request, result) in enumerate(zip(samples, requests, results)):
        if protocol == "oracle-tile":
            region_id = oracle_tile(sample)
            if region_id is None:
                result.update(status="oracle_unavailable", reason="no_containing_tile")
                continue
            crop = render_crop(sample, region_id, output_dir)
            forced = ("<think>\nI will inspect the supplied region.\n</think>\n<tool_call>\n"
                      f"<function=crop_zoom>\n<parameter=region_id>{region_id}</parameter>\n"
                      "</function>\n</tool_call>")
            append_tool_result(request, forced, crop)
            result["crop"] = crop
            result["forced_oracle_call"] = forced
        active.append(index)
    # The second batch contains only samples whose first reply requested a valid crop.
    for _ in range(2):
        if not active:
            break
        start = time.monotonic()
        replies = backend.generate_many([copy.deepcopy(requests[i]) for i in active], max_tokens)
        if len(replies) != len(active):
            raise RuntimeError("Inference backend returned the wrong number of results.")
        next_round = []
        for index, reply in zip(active, replies):
            result, request, sample = results[index], requests[index], samples[index]
            result["turns"].append(reply)
            result["completion_tokens"] += reply["completion_tokens"]
            if reply["finish_reason"] == "length":
                result.update(status="length_limit", reason="turn_output_budget_exhausted", truncated=True)
                continue
            try:
                call = parse_tool_call(reply["text"])
                if reply.get("tool_calls") and call is None:
                    raise ValueError("tool_call_without_valid_raw_text")
            except ValueError as exc:
                result.update(status="invalid_tool", reason=str(exc))
                continue
            if call is not None:
                if protocol == "full" or result["crop"] is not None:
                    result.update(status="invalid_tool", reason="tool_unavailable_or_called_twice")
                    continue
                crop = render_crop(sample, call["arguments"]["region_id"], output_dir)
                result["crop"] = crop
                append_tool_result(request, reply["text"], crop)
                next_round.append(index)
                continue
            try:
                values = (parse_geobox_answer(reply["text"], sample["target_type"]) if prompt_style == "geobox"
                          else parse_answer(reply["text"], sample["target_type"]))
                result.update(status="ok", prediction_norm1000=values)
            except ValueError as exc:
                result.update(status="invalid_answer", reason=str(exc))

        elapsed = (time.monotonic() - start) / len(active)
        for index in active:
            results[index]["latency_s"] += elapsed
        active = next_round
    for result in results:
        result["answer_coordinate_frame"] = "crop_norm1000" if result["crop"] else "full_norm1000"
    return results


def predict_sample(sample, backend, output_dir, protocol="full", max_tokens=1024, prompt_style="eomentor"):
    return predict_batch([sample], backend, output_dir, protocol, max_tokens, prompt_style=prompt_style)[0]
