"""Write score artifacts, visualizations, and human-readable benchmark reports."""
from __future__ import annotations

import csv
import fcntl
import json
import logging
import os
from collections import Counter
from pathlib import Path

from eomentor.grounding.geometry import box_polygon, scoring_contract

from .artifacts import (
    canonical_json,
    digest,
    implementation_digest,
    utc_now,
    write_json,
)
from .metrics import score_prediction, summarize
from .records import DATASET_TYPES
from .run_config import SCHEMA

LOGGER = logging.getLogger(__name__)


def save_metrics(output, manifest, samples, predictions):
    """Write per-record and aggregate scores with coverage, scorer identity and eligibility metadata."""
    if any(row.get("protocol") != manifest["config"]["protocol"] for row in predictions.values()):
        raise ValueError("The recorded predictions use a different protocol.")
    if manifest["config"]["protocol"] == "coarse-to-fine" and any(
            row.get("zoom_policy") != manifest["config"].get("zoom_policy")
            or row.get("refinement_context", "neutral") != manifest["config"].get("refinement_context", "neutral")
            for row in predictions.values()):
        raise ValueError("The prediction refinement policy differs from the run configuration.")
    scorer = scoring_contract()
    score_key = digest({"inference_comparison_key": manifest.get("comparison_key"),
                        "scoring": scorer, "scoring_code_sha256": implementation_digest()})
    scores = [score_prediction(s, predictions[s["id"]], manifest["config"].get("prompt_style", "eomentor"))
              for s in samples if s["id"] in predictions]
    complete = len(scores) == len(samples)
    metrics = {"schema": SCHEMA, "fingerprint": manifest["fingerprint"],
               "scoring_code_sha256": implementation_digest(),
               "scoring": scorer, "scoring_comparison_key": score_key,
               "comparison_key": manifest.get("comparison_key"),
               "privileged": manifest["config"]["protocol"] == "oracle-tile",
               "runtime_segments": manifest.get("runtime_segments", []),
               "protocol": manifest["config"]["protocol"], "split": manifest["config"]["split"],
               "complete": complete, "prediction_coverage_complete": complete,
               "completion_authority": "manifest.status=complete",
               "expected": len(samples), "processed": len(scores),
               "remaining": len(samples) - len(scores),
               "limited_smoke": bool(manifest["config"]["limit_per_dataset"]), **summarize(scores)}
    # A limited subset or ground-truth-guided run remains diagnostic even when every selected query is scored.
    metrics["official_result_eligible"] = (complete and metrics["split"] == "test"
                                           and not metrics["limited_smoke"] and not metrics["privileged"])
    if metrics["protocol"] == "coarse-to-fine":
        metrics["refinement"] = {"policy": manifest["config"]["zoom_policy"],
                                 "context": manifest["config"].get("refinement_context", "neutral"),
                                 "attempted": sum(r.get("crop") is not None for r in predictions.values()),
                                 "fallbacks": dict(Counter(r["fallback_reason"] for r in predictions.values()
                                                           if r.get("fallback_reason"))),
                                 "routing_uses_gt": False}
    metrics["oracle_available_subset"] = summarize([r for r in scores if r["status"] != "oracle_unavailable"])
    if not metrics["privileged"]:
        metrics.pop("oracle_available_subset")
    config = manifest["config"]
    adapter = config.get("adapters") or {}
    lineage = (config.get("model_lineage") or {}).get("content") or {}
    experiment = (lineage.get("training_identity") or adapter.get("training_identity") or {}).get("experiment")

    bounded = experiment in {"bounded_full", "bounded_matched"} and metrics["protocol"] != "coarse-to-fine"
    metrics["typed_route_applicable"] = bounded

    # Latency can be pooled only across compatible hardware, batch, and timing policies.
    hardware_keys = {digest({k: segment.get(k) for k in ("backend", "gpu", "cuda_version", "batch_size", "timing_scope")})
                     for segment in metrics["runtime_segments"]}
    metrics["latency_comparable"] = len(hardware_keys) == 1 and not manifest["config"].get("coarse_reference")
    metrics["latency_comparison_key"] = (digest([manifest.get("comparison_key"), sorted(hardware_keys)])
                                          if metrics["latency_comparable"] else None)

    def hide_inapplicable(value):
        if not isinstance(value, dict):
            return
        if not bounded and "typed_route_valid_rate" in value:
            value["typed_route_valid_rate"] = None
        if not metrics["latency_comparable"] and "mean_latency_s" in value:
            value["mean_latency_s"] = None
        for child in value.values():
            if isinstance(child, dict):
                hide_inapplicable(child)

    for key in ("by_dataset", "by_type", "micro_all_samples", "in_frame_by_dataset", "valid_gt_by_dataset",
                "oracle_available_subset"):
        hide_inapplicable(metrics.get(key))
    columns = ["scope", "dataset", "n", "n_valid_gt", "mIoU", "mRIoU", "acc@0.5", "acc@0.7",
               "valid_answer_rate", "crop_rate"]
    csv_tmp = output / "metrics.csv.tmp"
    scores_tmp = output / "scores.jsonl.tmp"
    with csv_tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for scope in ("by_dataset", "valid_gt_by_dataset", "in_frame_by_dataset", "by_type"):
            for name, values in metrics[scope].items():
                writer.writerow({"scope": scope, "dataset": name, **values})
        writer.writerow({"scope": "micro_all_samples", "dataset": "all", **metrics["micro_all_samples"]})
        for scope in ("macro_datasets", "macro_hbb_datasets", "macro_obb_datasets"):
            writer.writerow({"scope": scope, "dataset": "all", **metrics[scope]})
    with scores_tmp.open("w", encoding="utf-8") as handle:
        for row in scores:
            handle.write(canonical_json(row) + "\n")
    os.replace(csv_tmp, output / "metrics.csv")
    os.replace(scores_tmp, output / "scores.jsonl")
    write_json(output / "metrics.json", metrics)
    return metrics, scores


def visualize(output, samples, scores, limit):
    """Overlay predictions and annotations in source-image coordinates for the requested subset."""
    from PIL import Image, ImageDraw

    by_id = {s["id"]: s for s in samples}
    folder = output / "visualizations"
    folder.mkdir(exist_ok=True)
    for score in scores[:limit]:
        sample = by_id[score["id"]]
        with Image.open(sample["image_path"]) as image:
            image = image.convert("RGB")
            image.thumbnail((1280, 1280))
        sx, sy = image.width / sample["image_size"][0], image.height / sample["image_size"][1]
        draw = ImageDraw.Draw(image)
        for values, color in ((sample["gt_px"], "lime"), (score["prediction_px"], "red")):
            if values is not None:
                points = [(x * sx, y * sy) for x, y in box_polygon(values, sample["target_type"], strict=False)]
                draw.line(points + points[:1], fill=color, width=3)
        draw.text((5, 5), f"GT=green Prediction=red IoU={score['iou']:.4f} {score['status']}", fill="yellow")
        image.save(folder / (digest(score["id"])[:20] + ".jpg"), quality=92)


def percent(value, decimals=2):
    return "-" if value is None else f"{value * 100:.{decimals}f}"


def overlap_key(values):
    return "mRIoU" if "mRIoU" in values else "mIoU"


def run_identity(manifest, metrics):
    config = manifest.get("config") or {}
    lineage = (config.get("model_lineage") or {}).get("content") or {}
    identity = lineage.get("training_identity") or (config.get("adapters") or {}).get("training_identity") or {}
    experiment = identity.get("experiment") or ("base-model" if not config.get("adapters") else "unknown")
    hardware = sorted({f"{seg.get('gpu')} @ {seg.get('hostname')}" for seg in metrics.get("runtime_segments") or []})
    flag = ("official" if metrics.get("official_result_eligible")
            else "smoke" if metrics.get("limited_smoke") else "non-official")
    return config, identity, experiment, "; ".join(hardware) or "-", flag


def metric_row(name, typ, values):
    tokens = values.get("mean_generated_tokens")
    latency = values.get("mean_latency_s")
    return (f"| {name} | {typ} | {values.get('n', '-')} | {values.get('n_valid_gt', '-')} | "
            f"{percent(values.get(overlap_key(values)))} | {percent(values.get('acc@0.5'))} | "
            f"{percent(values.get('acc@0.7'))} | {percent(values.get('valid_answer_rate'))} | "
            f"{percent(values.get('crop_rate'))} | {percent(values.get('tile_contains_gt_rate'))} | "
            f"{'-' if tokens is None else format(tokens, '.1f')} | {'-' if latency is None else format(latency, '.2f')} | "
            f"{json.dumps(values.get('statuses') or {}, ensure_ascii=False)} |")


ROW_HEADER = (("| Dataset | Type | n | Valid GT | mIoU / mRIoU | Acc@0.5 | Acc@0.7 | Valid answers (%) | Crop rate (%) | "
               "Crop contains target (%) | Mean tokens | Mean latency (s) | Status counts |"),
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")


def wide_table(metrics, label):
    """Keep one row per model with source-specific metrics followed by macro averages."""
    by_dataset = metrics.get("by_dataset") or {}
    macro_h, macro_o = metrics.get("macro_hbb_datasets") or {}, metrics.get("macro_obb_datasets") or {}
    columns, values = ["Model"], [label]
    for ds, typ in DATASET_TYPES.items():
        key = "mIoU" if typ == "hbb" else "mRIoU"
        v = by_dataset.get(ds) or {}
        columns += [f"{ds} {key}", f"{ds} Acc@0.5", f"{ds} Acc@0.7"]
        values += [percent(v.get(key)), percent(v.get("acc@0.5")), percent(v.get("acc@0.7"))]
    columns += ["HBB Avg mIoU", "HBB Avg Acc@0.5", "HBB Avg Acc@0.7", "OBB Avg mRIoU", "OBB Avg Acc@0.5", "OBB Avg Acc@0.7"]
    values += [percent(macro_h.get("mIoU")), percent(macro_h.get("acc@0.5")), percent(macro_h.get("acc@0.7")),
               percent(macro_o.get("mRIoU")), percent(macro_o.get("acc@0.5")), percent(macro_o.get("acc@0.7"))]
    return ["| " + " | ".join(columns) + " |", "| --- |" + " ---: |" * (len(columns) - 1), "| " + " | ".join(values) + " |"]


def render_markdown(metrics, manifest):
    config, identity, experiment, hardware, flag = run_identity(manifest, metrics)
    versions, settings, scoring = config.get("versions") or {}, config.get("backend_settings") or {}, metrics.get("scoring") or {}
    label = f"{experiment}/{identity.get('checkpoint', '-')} ({metrics.get('protocol')})"
    lines = [
        f"# EOMentor evaluation: {experiment} · {metrics.get('protocol')} · {metrics.get('split')} · {flag}", "",
        "| Setting | Value |", "| --- | --- |",
        f"| Recorded (UTC) | {utc_now()} |",
        f"| Experiment / checkpoint / seed | {experiment} / {identity.get('checkpoint', '-')} / {identity.get('seed', '-')} |",
        f"| Base model | {Path(str((config.get('model') or {}).get('path', '-'))).name} |",
        f"| Thinking prefix | enable_thinking={config.get('enable_thinking', '-')} |",
        f"| Protocol / split / limit per source | {metrics.get('protocol')} / {metrics.get('split')} / {config.get('limit_per_dataset', '-')} |",
        f"| Records | expected {metrics.get('expected')} / scored {metrics.get('processed')} / remaining {metrics.get('remaining')} |",
        (f"| Inference backend | {config.get('inference_backend', '-')} {versions.get('vllm') or versions.get('transformers') or ''}, "
         f"chunk {settings.get('chunk_size', '-')} / per turn {config.get('max_tokens_per_turn', '-')} token |"),
        f"| Hardware | {hardware} |",
        (f"| Status | {manifest.get('status', '-')}; official_result_eligible={str(metrics.get('official_result_eligible')).lower()}; "
         f"limited_smoke={str(metrics.get('limited_smoke')).lower()}; privileged={str(metrics.get('privileged')).lower()} |"),
        f"| Comparison key / scoring key | {str(metrics.get('comparison_key') or '-')[:16]} / {str(metrics.get('scoring_comparison_key') or '-')[:16]} |",
        (f"| Scoring contract | HBB {scoring.get('hbb', '-')}; OBB {scoring.get('obb', '-')}; "
         f"Shapely {scoring.get('shapely_version', '-')} / GEOS {scoring.get('geos_version', '-')} |"),
        f"| Invalid official annotations | {len(manifest.get('invalid_gt') or [])} included with zero overlap |",
        f"| Inference / scoring code SHA | {str(config.get('code_sha256') or '-')[:16]} / {str(metrics.get('scoring_code_sha256') or '-')[:16]} |",
        "", "## Per-source results (official denominator, percentages)", "", *ROW_HEADER,
    ]
    by_dataset = metrics.get("by_dataset") or {}
    for ds, typ in DATASET_TYPES.items():
        if ds in by_dataset:
            lines.append(metric_row(ds, typ.upper(), by_dataset[ds]))
    macro_h, macro_o = metrics.get("macro_hbb_datasets") or {}, metrics.get("macro_obb_datasets") or {}
    hbb_count = sum(DATASET_TYPES[ds] == "hbb" for ds in by_dataset)
    obb_count = sum(DATASET_TYPES[ds] == "obb" for ds in by_dataset)
    lines.append(f"| **HBB Avg.** | HBB | | | {percent(macro_h.get('mIoU'))} | {percent(macro_h.get('acc@0.5'))} | "
                 f"{percent(macro_h.get('acc@0.7'))} | | | | | | {hbb_count} equally weighted sources |")
    lines.append(f"| **OBB Avg.** | OBB | | | {percent(macro_o.get('mRIoU'))} | {percent(macro_o.get('acc@0.5'))} | "
                 f"{percent(macro_o.get('acc@0.7'))} | | | | | | {obb_count} equally weighted sources |")
    if metrics.get("micro_all_samples"):
        lines.append(metric_row("All records (micro)", "Mixed", metrics["micro_all_samples"]))
    diagnostics = []
    for scope, title in (("valid_gt_by_dataset", "Valid GT subset"), ("in_frame_by_dataset", "In-frame GT subset")):
        for ds, values in (metrics.get(scope) or {}).items():
            if values.get("n") != (by_dataset.get(ds) or {}).get("n"):
                diagnostics.append(metric_row(f"{ds} ({title})", DATASET_TYPES.get(ds, "-").upper(), values))
    if diagnostics:
        lines += ["", "## Diagnostic subsets with different denominators", "", *ROW_HEADER, *diagnostics]
    if metrics.get("refinement"):
        refinement = metrics["refinement"]
        policy = refinement["policy"]
        lines += ["", "## Coarse-to-fine refinement", "",
                  (f"Crop if predicted-to-image long edge ratio is below {policy['threshold']} with expansion factor {policy['expansion']} . "
                   "Ground truth is used only for scoring."), "",
                  (f"Crop attempts: {refinement['attempted']}  / fallbacks: {refinement['fallbacks']}. "
                   "Token and latency totals include both passes and fallback attempts."), "",
                  f"Crop context: `{refinement.get('context', 'neutral')}`. ", "",
                  "Saved traces include both responses and the tool message."]
        if config.get("coarse_reference"):
            reference = config["coarse_reference"]
            lines += ["", (f"Reused full-image predictions from `{reference['path']}` with fingerprint `{reference['fingerprint']}`. "
                           "Original full-image token counts are included. Cached latency is excluded from hardware comparisons.")]
    wide = wide_table(metrics, label)
    lines += ["", "## Benchmark summary", "", *wide, ""]
    return "\n".join(lines), wide


def append_ledger(ledger, manifest, metrics, wide, output):
    """Append a completed run under a file lock so simultaneous reports cannot interleave."""
    config, identity, experiment, hardware, flag = run_identity(manifest, metrics)
    micro = metrics.get("micro_all_samples") or {}
    tokens = micro.get("mean_generated_tokens")
    section = [
        "",
        (f"## {utc_now()} · {experiment} · {identity.get('checkpoint', '-')} · seed{identity.get('seed', '-')} · "
         f"{metrics.get('protocol')} · {metrics.get('split')} · {manifest.get('status')} · {flag}"),
        "",
        (f"Predictions finished {manifest.get('predictions_finished_at') or manifest.get('finished_at') or '-'}; "
         f"Scored {manifest.get('scored_at') or manifest.get('finished_at') or '-'}; Hardware {hardware}; "
         f"Backend {config.get('inference_backend', '-')}; comparison key {str(metrics.get('comparison_key') or '-')[:8]} / "
         f"scoring key {str(metrics.get('scoring_comparison_key') or '-')[:8]}; n={metrics.get('expected')}; "
         f"Valid answers {percent(micro.get('valid_answer_rate'), 1)}%; token {'-' if tokens is None else format(tokens, '.0f')}; "
         f"Crop rate {percent(micro.get('crop_rate'), 1)}%; invalid GT {len(manifest.get('invalid_gt') or [])}; output `{output}`"),
        "", *wide,
    ]
    ledger = Path(ledger)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if handle.tell() == 0:
            handle.write("# EOMentor evaluation ledger\n\nCompleted runs are appended below. The official tag identifies full benchmark evaluations. "
                         "Smoke runs are sampled. All overlap and accuracy values are percentages.\n")
        handle.write("\n".join(section) + "\n")


def write_reports(output, manifest, metrics, args):
    text, wide = render_markdown(metrics, manifest)
    path = Path(output) / "evaluation_metrics.md"
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)
    ledger = getattr(args, "ledger", None)
    if ledger is None and hasattr(args, "project_root"):
        ledger = Path(args.project_root) / "evaluation/output/results_ledger.md"
    if metrics.get("complete") and ledger is not None and not getattr(args, "no_ledger", False):
        try:
            append_ledger(ledger, manifest, metrics, wide, output)
        except OSError as exc:
            LOGGER.warning("Could not append the run to the ledger. Local metrics were saved: %s", exc)
    return path
