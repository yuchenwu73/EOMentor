"""Validate saved prediction traces and load compatible first-pass predictions."""
from __future__ import annotations

import math
from pathlib import Path

from eomentor.grounding.geometry import tile_box
from eomentor.grounding.protocol import answer_parser, parse_answer, parse_tool_call
from eomentor.grounding.rollout import predicted_crop_call

from .artifacts import digest, file_sha, read_jsonl, strict_json
from .metrics import TERMINAL_STATUSES
from .records import DATASET_TYPES
from .run_config import SCHEMA


def validate_coarse_to_fine(record):
    """Replay which answer was used so saved crop and fallback decisions remain auditable."""
    policy = record.get("zoom_policy")
    if (not isinstance(policy, dict) or set(policy) != {"threshold", "expansion"}
            or any(isinstance(v, bool) or not isinstance(v, (int, float))
                   or not math.isfinite(v) for v in policy.values())
            or not 0 < policy["threshold"] <= 1 or policy["expansion"] < 1):
        raise ValueError("Invalid prediction-based crop policy.")
    turns, crop = record["turns"], record.get("crop")
    index = record.get("answer_turn_index")
    if type(index) is not int or index not in (0, 1):
        raise ValueError("Invalid refinement answer turn index.")
    if crop is None:
        if len(turns) != 1 or index != 0 or record.get("forced_crop_call") or record.get("fallback_reason"):
            raise ValueError("A coarse-to-fine trace without a crop must contain exactly one full-image turn.")
        return
    if len(turns) != 2 or record["status"] != "ok":
        raise ValueError("A coarse-to-fine trace with a crop must include both responses.")
    parse_answer(turns[0]["text"], record["target_type"])
    call = parse_tool_call(record.get("forced_crop_call", ""))
    if call is None or call["arguments"]["region_id"] != crop["region_id"]:
        raise ValueError("The requested refinement window differs from the executed crop.")
    expected_call = predicted_crop_call(crop["region_id"], turns[0]["text"], record.get("refinement_context", "neutral"))
    if record["forced_crop_call"] != expected_call:
        raise ValueError("Crop messages do not match the recorded full-image cue policy.")
    refinement = turns[1]
    failure = None
    try:
        if refinement["finish_reason"] == "length":
            raise ValueError("refinement_length_limit")
        if parse_tool_call(refinement["text"]) is not None or refinement.get("tool_calls"):
            raise ValueError("refinement_called_tool_again")
        parse_answer(refinement["text"], record["target_type"])
    except ValueError as exc:
        failure = str(exc)
    if record.get("fallback_reason") != failure or index != (0 if failure else 1):
        raise ValueError("The recorded fallback disagrees with the refinement response.")


def validate_prediction(record, fingerprint=None, prompt_style="eomentor"):
    """Reconcile the stored status, tokens, crop window and answer against the raw turns."""
    parse_output = answer_parser(prompt_style)
    if prompt_style == "geobox" and (record.get("protocol") != "full" or record.get("crop") is not None):
        raise ValueError("GeoBox-R1 predictions require the full-image protocol.")
    if record.get("schema") != SCHEMA or (fingerprint is not None and record.get("run_fingerprint") != fingerprint):
        raise ValueError("Prediction schema or fingerprint mismatch.")
    status = record.get("status")
    if status not in TERMINAL_STATUSES:
        raise ValueError("Prediction does not have a terminal model status.")
    if record.get("protocol") not in {"full", "agent", "adaptive", "coarse-to-fine", "oracle-tile"}:
        raise ValueError("The prediction has no recognized evaluation protocol.")
    if (record.get("dataset") not in DATASET_TYPES
            or record.get("target_type") != DATASET_TYPES[record["dataset"]]):
        raise ValueError("Prediction source and output geometry do not match.")
    tokens = record.get("completion_tokens")
    latency = record.get("latency_s")
    turns = record.get("turns")
    if (type(tokens) is not int or tokens < 0 or type(record.get("truncated")) is not bool
            or isinstance(latency, bool) or not isinstance(latency, (int, float))
            or not math.isfinite(latency) or latency < 0
            or not isinstance(turns, list) or not 0 <= len(turns) <= 2):
        raise ValueError("Invalid token count, latency or turn structure.")
    for turn in turns:
        if (not isinstance(turn, dict) or not isinstance(turn.get("text"), str)
                or type(turn.get("completion_tokens")) is not int or turn["completion_tokens"] < 0
                or turn.get("finish_reason") not in {"stop", "length", "tool_calls"}
                or not isinstance(turn.get("tool_calls", []), list)):
            raise ValueError("Invalid response turn.")
    if sum(t["completion_tokens"] for t in turns) != tokens:
        raise ValueError("Total token count differs from the sum of turns.")
    if bool(any(t["finish_reason"] == "length" for t in turns)) != record["truncated"]:
        raise ValueError("Truncation flag differs from the response trace.")
    crop = record.get("crop")
    if crop is not None and (not isinstance(crop, dict) or not isinstance(crop.get("box_px"), list)
                             or len(crop["box_px"]) != 4):
        raise ValueError("Invalid recorded crop.")
    if crop is not None:
        tile_box((1000, 1000), crop.get("region_id"))
    if record["protocol"] == "coarse-to-fine":
        validate_coarse_to_fine(record)
    # When refinement falls back, the recorded answer still belongs to the original full-image view.
    frame = ("crop_norm1000" if crop is not None and record.get("answer_turn_index", 1) != 0
             else "full_norm1000")
    if record.get("answer_coordinate_frame") != frame:
        raise ValueError("Prediction coordinate frame differs from the executed action.")
    if status == "ok":
        index = record.get("answer_turn_index", len(turns) - 1)
        if (type(index) is not int or not 0 <= index < len(turns)
                or (record["protocol"] != "coarse-to-fine" and index != len(turns) - 1)
                or parse_output(turns[index]["text"], record["target_type"]) != record.get("prediction_norm1000")):
            raise ValueError("Successful prediction does not match the original response.")
        if record["protocol"] == "coarse-to-fine":
            if parse_tool_call(turns[index]["text"]) is not None:
                raise ValueError("An answer turn cannot call a tool.")
            return
        calls = [parse_tool_call(turn["text"]) for turn in turns]
        if calls[-1] is not None:
            raise ValueError("A successful final turn cannot call a tool.")
        forced = record.get("forced_oracle_call")
        protocol = record.get("protocol")
        if protocol == "full" and crop is not None:
            raise ValueError("The full-image protocol cannot use a crop.")
        if forced is not None:
            call = parse_tool_call(forced)
            if (protocol != "oracle-tile" or crop is None or len(turns) != 1
                    or call is None or call["arguments"]["region_id"] != crop["region_id"]):
                raise ValueError("The prescribed oracle window differs from the executed crop.")
        elif crop is None:
            if len(turns) != 1 or calls != [None]:
                raise ValueError("A direct answer must have one response turn.")
        elif (len(turns) != 2 or calls[0] is None
              or calls[0]["arguments"]["region_id"] != crop["region_id"]):
            raise ValueError("The executed region differs from the model's original tool call.")
    elif record.get("prediction_norm1000") is not None:
        raise ValueError("A failed prediction cannot contain cached answer coordinates.")
    if prompt_style == "geobox" and status == "invalid_answer":
        if len(turns) != 1 or turns[0]["finish_reason"] == "length":
            raise ValueError("An invalid GeoBox-R1 answer must have one untruncated response.")
        if parse_tool_call(turns[0]["text"]) is not None or turns[0].get("tool_calls"):
            raise ValueError("A tool error cannot be marked as an invalid GeoBox-R1 answer.")
        try:
            parse_output(turns[0]["text"], record["target_type"])
        except ValueError as exc:
            if record.get("reason") != str(exc):
                raise ValueError("The reported GeoBox-R1 parse failure differs from the source response.") from exc
        else:
            raise ValueError("A valid GeoBox-R1 answer cannot be marked invalid.")
    if not turns and status != "oracle_unavailable":
        raise ValueError("Terminal prediction is missing its response trace.")


def read_predictions(path, expected_ids, fingerprint=None, prompt_style="eomentor"):
    records = {}
    if Path(path).is_file():
        for record in read_jsonl(path):
            sid = record["id"]
            if sid not in expected_ids or sid in records:
                raise ValueError(f"Prediction ID is duplicated or absent from the frozen set: {sid}")
            validate_prediction(record, fingerprint, prompt_style)
            records[sid] = record
    return records


def load_coarse_reference(path, config, samples):
    """Reuse a completed first pass only when its model, generation settings and samples match."""
    manifest = strict_json((path / "manifest.json").read_text())
    original = manifest["config"]
    if (manifest.get("status") != "complete" or original.get("protocol") != "full"
            or original.get("cue_intervention")):
        raise ValueError("The coarse reference must be a completed full-image run.")
    if digest(original) != manifest["fingerprint"]:
        raise ValueError("Full-image reference configuration fingerprint mismatch.")
    keys = ("schema", "split", "seed", "max_tokens_per_turn", "temperature", "max_length",
            "inference_backend", "backend_settings", "inference_environment", "image_max_tokens",
            "max_pixels", "bbox_format", "enable_thinking", "preserve_thinking", "template_backend",
            "dtype", "versions", "prompt_sha256")
    for key in keys:
        if original.get(key) != config.get(key):
            raise ValueError(f"Full-image reference uses different generation settings: {key}")
    for key in ("model", "adapters"):
        if (original.get(key) or {}).get("files_sha256") != (config.get(key) or {}).get("files_sha256"):
            raise ValueError(f"Full-image reference uses different model files: {key}")
    source_samples = list(read_jsonl(path / "samples.jsonl"))
    if digest(source_samples) != original["selected_samples_sha256"]:
        raise ValueError("The saved full-image reference samples have changed.")
    source = {s["id"]: s for s in source_samples}
    if len(source) != len(source_samples):
        raise ValueError("Duplicate sample IDs in full-image reference.")
    for sample in samples:
        cached = source.get(sample["id"])
        fields = ("id", "dataset", "target_type", "query", "image_size", "gt_px")
        if (cached is None or any(sample[k] != cached[k] for k in fields)
                or sample["image_identity"]["sha256"] != cached["image_identity"]["sha256"]):
            raise ValueError(f"Full-image reference input or ground truth differs for {sample['id']}.")
    prediction_sha = file_sha(path / "predictions.jsonl")
    if prediction_sha != manifest.get("predictions_sha256"):
        raise ValueError("Full-image reference predictions do not match their checksum.")
    predictions = read_predictions(path / "predictions.jsonl", set(source), manifest["fingerprint"], original.get("prompt_style", "eomentor"))
    if set(predictions) != set(source) or any(p["protocol"] != "full" for p in predictions.values()):
        raise ValueError("Incomplete reference predictions or inconsistent protocol.")
    reference = {"path": str(path.resolve()), "fingerprint": manifest["fingerprint"],
                 "predictions_sha256": prediction_sha, "samples_used": len(samples),
                 "code_sha256": original["code_sha256"], "runtime_segments": manifest.get("runtime_segments", []),
                 "cost_accounting": "original full tokens retained; wall time not compared across cached stages"}
    return {s["id"]: predictions[s["id"]] for s in samples}, reference
