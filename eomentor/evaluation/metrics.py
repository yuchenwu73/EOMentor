"""Score model traces in original-image coordinates and aggregate benchmark metrics."""
from __future__ import annotations

from collections import Counter

from eomentor.grounding.geometry import (
    box_polygon,
    convex_traversal,
    iou,
    map_to_full,
    tile_box,
)
from eomentor.grounding.protocol import answer_parser, parse_answer, typed_route_valid
from eomentor.grounding.rollout import predicted_tile

from .records import DATASET_TYPES

TERMINAL_STATUSES = {"ok", "invalid_answer", "invalid_tool", "length_limit", "oracle_unavailable"}


def score_prediction(sample, prediction, prompt_style="eomentor"):
    """Score in the original image, using the recorded answer turn to choose its coordinate frame."""
    if prediction["status"] not in TERMINAL_STATUSES:
        raise ValueError("Only completed model responses can be scored.")
    if any(prediction.get(k) != sample[k] for k in ("id", "dataset", "target_type")):
        raise ValueError("Prediction ID, source or geometry differs from the frozen sample.")
    score = {"id": sample["id"], "dataset": sample["dataset"], "target_type": sample["target_type"],
             "status": prediction["status"], "iou": 0.0, "prediction_px": None,
             "gt_valid": sample.get("gt_valid", True), "gt_in_frame": sample["gt_in_frame"],
             "tile_contains_gt": None, "obb_reordered": False,
             "used_crop": prediction.get("crop") is not None,
             "completion_tokens": prediction["completion_tokens"], "latency_s": prediction["latency_s"],
             "truncated": prediction["truncated"],
             "tool_attempts": sum(max(t["text"].count("<tool_call>"), len(t.get("tool_calls", [])),
                                      int("<tool_call" in t["text"])) for t in prediction["turns"]),
             "typed_route_valid": typed_route_valid(prediction["turns"])}
    crop = prediction.get("crop")

    score["accepted_tool_calls"] = int(crop is not None and prediction["protocol"] in {"agent", "adaptive"})
    if prediction["protocol"] == "coarse-to-fine" and prediction["status"] == "ok":
        coarse = parse_answer(prediction["turns"][0]["text"], sample["target_type"])
        expected_tile = predicted_tile(coarse, sample["target_type"], sample["image_size"],
                                       **prediction["zoom_policy"])
        if expected_tile != (crop["region_id"] if crop else None):
            raise ValueError("The crop does not match the full-image prediction and refinement policy.")
    # Derive the window from its grid address so a malformed stored crop cannot shift the scored box.
    region = tile_box(sample["image_size"], crop["region_id"]) if crop else None
    if crop:
        assert region is not None
        if list(region) != crop["box_px"]:
            raise ValueError(f"Recorded crop boundaries differ from the window for {sample['id']}.")
        if score["gt_valid"]:
            score["tile_contains_gt"] = all(
                region[0] <= x <= region[2] and region[1] <= y <= region[3]
                for x, y in box_polygon(sample["gt_px"], sample["target_type"]))
    if prediction["status"] == "ok":

        answer_index = prediction.get("answer_turn_index", len(prediction["turns"]) - 1)
        values = answer_parser(prompt_style)(prediction["turns"][answer_index]["text"], sample["target_type"])
        answer_region = region if prediction["answer_coordinate_frame"] == "crop_norm1000" else None
        pixels = map_to_full(values, sample["target_type"], sample["image_size"], answer_region)
        score["prediction_px"] = pixels
        if sample["target_type"] == "obb":
            score["obb_reordered"] = not convex_traversal(box_polygon(values, "obb", strict=False))

        if score["gt_valid"]:
            score["iou"] = iou(pixels, sample["gt_px"], sample["target_type"])
    return score


def summarize(scores):
    """Calculate record-weighted metrics and separate macro averages over HBB and OBB sources."""
    def group(items):
        n = len(items)
        crops = [r for r in items if r["used_crop"]]
        attempts = sum(r["tool_attempts"] for r in items)
        types = {r["target_type"] for r in items}

        overlap_key = "mRIoU" if types == {"obb"} else "mIoU"

        def average(key):
            return sum(r[key] for r in items) / n if n else None
        summary = {"n": n, "n_valid_gt": sum(r["gt_valid"] for r in items), overlap_key: average("iou"),
                   "acc@0.5": sum(r["iou"] >= 0.5 for r in items) / n if n else None,
                   "acc@0.7": sum(r["iou"] >= 0.7 for r in items) / n if n else None,
                   "valid_answer_rate": sum(r["status"] == "ok" for r in items) / n if n else None,
                   "crop_rate": len(crops) / n if n else None,
                   "tool_call_rate": sum(r["tool_attempts"] > 0 for r in items) / n if n else None,
                   "tool_valid_rate": (sum(r.get("accepted_tool_calls", int(r["used_crop"] and r["tool_attempts"] > 0))
                                           for r in items) / attempts if attempts else None),
                   "typed_route_valid_rate": average("typed_route_valid"),
                   "tile_contains_gt_rate": (sum(bool(r["tile_contains_gt"]) for r in crops) / len(crops)
                                             if crops else None),
                   "mean_generated_tokens": average("completion_tokens"), "mean_latency_s": average("latency_s"),
                   "truncation_rate": average("truncated"), "statuses": dict(Counter(r["status"] for r in items))}
        if "obb" in types:
            summary["obb_reordered_rate"] = average("obb_reordered")
        return summary

    def macro(groups, keys):
        return {key: sum(v[key] for v in groups.values()) / len(groups) if groups else None for key in keys}

    datasets = {ds: group([r for r in scores if r["dataset"] == ds])
                for ds in DATASET_TYPES if any(r["dataset"] == ds for r in scores)}
    hbb_sets = {ds: v for ds, v in datasets.items() if DATASET_TYPES[ds] == "hbb"}
    obb_sets = {ds: v for ds, v in datasets.items() if DATASET_TYPES[ds] == "obb"}
    return {"by_dataset": datasets, "micro_all_samples": group(scores),
            "macro_datasets": macro(datasets, ("acc@0.5", "acc@0.7")),
            "macro_hbb_datasets": macro(hbb_sets, ("mIoU", "acc@0.5", "acc@0.7")),
            "macro_obb_datasets": macro(obb_sets, ("mRIoU", "acc@0.5", "acc@0.7")),
            "by_type": {typ: group([r for r in scores if r["target_type"] == typ]) for typ in ("hbb", "obb")},
            "in_frame_by_dataset": {ds: group([r for r in scores if r["dataset"] == ds and r["gt_in_frame"]])
                                    for ds in datasets},
            "valid_gt_by_dataset": {ds: group([r for r in scores if r["dataset"] == ds and r["gt_valid"]])
                                    for ds in datasets}}
