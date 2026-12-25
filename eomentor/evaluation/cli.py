"""Command-line benchmark runner with resumable predictions and offline scoring."""
from __future__ import annotations

import argparse
import fcntl
import json
import logging
import math
import os
import sys
from collections import Counter
from pathlib import Path

from eomentor.grounding.backends import make_backend
from eomentor.grounding.geometry import scoring_contract
from eomentor.grounding.rollout import predict_batch

from .artifacts import (
    canonical_json,
    digest,
    file_sha,
    implementation_digest,
    read_jsonl,
    strict_json,
    utc_now,
    write_json,
)
from .prediction_store import (
    load_coarse_reference,
    read_predictions,
    validate_prediction,
)
from .records import DATASET_TYPES, invalid_gt_report, load_samples
from .reporting import save_metrics, visualize, write_reports
from .run_config import SCHEMA, comparison_key, run_config

LOGGER = logging.getLogger(__name__)


def evaluate(args):
    """Hold the run-directory lock while generating predictions or replacing score artifacts."""
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another evaluation is using this output directory.") from exc
        return evaluate_locked(args)


def evaluate_locked(args):
    """Validate frozen inputs, resume the outstanding records, or rescore saved predictions offline."""
    output = args.output_dir
    manifest_path = output / "manifest.json"
    samples_path = output / "samples.jsonl"
    predictions_path = output / "predictions.jsonl"
    # Offline scoring uses the saved sample snapshot and predictions, so it does not initialize a model.
    if args.stage == "score":
        manifest = strict_json(manifest_path.read_text())
        if digest(manifest["config"]) != manifest["fingerprint"]:
            raise ValueError("The saved manifest does not match its fingerprint.")
        samples = list(read_jsonl(samples_path))
        if digest(samples) != manifest["config"]["selected_samples_sha256"]:
            raise ValueError("The frozen sample list or annotations have changed.")
        if manifest.get("comparison_key") != comparison_key(manifest["config"], samples):
            raise ValueError("The comparison key does not match this run.")
        expected_sha = manifest.get("predictions_sha256")
        if expected_sha and file_sha(predictions_path) != expected_sha:
            raise ValueError("The prediction checksum differs from the manifest.")
        predictions = read_predictions(predictions_path, {s["id"] for s in samples}, manifest["fingerprint"], manifest["config"].get("prompt_style", "eomentor"))

        manifest.update(status="scoring", official_result_eligible=False,
                        scoring_attempt={"started_at": utc_now(), "code_sha256": implementation_digest()})
        write_json(manifest_path, manifest)
        try:
            metrics, scores = save_metrics(output, manifest, samples, predictions)
            if args.visualize:
                visualize(output, samples, scores, args.visualize)
            manifest.update(status="complete" if metrics["complete"] else "incomplete",
                            scored_at=utc_now(), scoring_code_sha256=implementation_digest(),
                            scoring=metrics["scoring"], scoring_comparison_key=metrics["scoring_comparison_key"],
                            official_result_eligible=metrics["official_result_eligible"])
            if metrics["complete"]:
                manifest["predictions_sha256"] = file_sha(predictions_path)
                manifest.pop("last_error", None)
            manifest["scoring_attempt"]["status"] = "complete" if metrics["complete"] else "incomplete"
            write_json(manifest_path, manifest)
            write_reports(output, manifest, metrics, args)
        except (Exception, KeyboardInterrupt) as exc:
            manifest.update(status="scoring_failed", official_result_eligible=False,
                            last_error=f"{type(exc).__name__}: {exc}", updated_at=utc_now())
            manifest["scoring_attempt"]["status"] = "failed"
            write_json(manifest_path, manifest)
            raise
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        return 0 if metrics["complete"] else 2
    samples, sources = load_samples(args)
    invalid_gt = invalid_gt_report(samples)
    print(f"Validated {len(samples)} records by source: {dict(Counter(s['dataset'] for s in samples))}", flush=True)
    if invalid_gt:
        write_json(output / "invalid_gt.json", {"policy": "kept_in_official_denominator_iou_zero_no_repair_no_drop",
                                                "count": len(invalid_gt), "issues": invalid_gt, "time": utc_now()})
        print(f"{len(invalid_gt)} official annotations have invalid geometry {dict(Counter(r['dataset'] for r in invalid_gt))} "
              f"and receive zero overlap. See {output / 'invalid_gt.json'}", flush=True)
    config = run_config(args, samples, sources)
    coarse_predictions = None
    if getattr(args, "coarse_run", None):
        coarse_predictions, config["coarse_reference"] = load_coarse_reference(args.coarse_run, config, samples)
    fingerprint = digest(config)
    # Resume against the exact frozen configuration before reusing any stored prediction.
    if manifest_path.exists():
        manifest = strict_json(manifest_path.read_text())
        if not args.resume or manifest["fingerprint"] != fingerprint or manifest["config"] != config:
            raise ValueError("The output already exists. Use --resume with the original checkpoint, data, software and settings.")
        if digest(list(read_jsonl(samples_path))) != config["selected_samples_sha256"]:
            raise ValueError("The recorded samples have changed.")
        if manifest.get("comparison_key") != comparison_key(config, samples):
            raise ValueError("The comparison key does not match this run.")
        if manifest.get("predictions_sha256") and file_sha(predictions_path) != manifest["predictions_sha256"]:
            raise ValueError("The completed predictions have changed.")
    else:
        if any(p.name not in {".lock", "invalid_gt.json"} for p in output.iterdir()):
            raise ValueError("The output directory contains files but has no run manifest.")
        with samples_path.open("w", encoding="utf-8") as handle:
            for sample in samples:
                handle.write(canonical_json(sample) + "\n")
        manifest = {"fingerprint": fingerprint, "config": config, "created_at": utc_now(), "status": "prepared",
                    "comparison_key": comparison_key(config, samples), "privileged": args.protocol == "oracle-tile",
                    "invalid_gt": invalid_gt}
        write_json(manifest_path, manifest)
    if args.stage == "check":
        print(f"Check complete. Manifest: {manifest_path}", flush=True)
        return 0
    predictions = read_predictions(predictions_path, {s["id"] for s in samples}, fingerprint, config.get("prompt_style", "eomentor"))
    pending = [s for s in samples if s["id"] not in predictions]
    errors_path = output / "errors.jsonl"
    failures = Counter(row["id"] for row in read_jsonl(errors_path)) if errors_path.exists() else Counter()
    current = []
    try:
        if args.stage == "all":
            scoring_contract()
        if pending:
            if any(failures[s["id"]] >= args.max_attempts for s in pending):
                raise RuntimeError("One or more records reached the retry limit. Inspect errors.jsonl before resuming.")
            backend = make_backend(args)

            segment = {"started_at": utc_now(), "first_pending_id": pending[0]["id"], **backend.runtime}
            manifest.setdefault("runtime_segments", []).append(segment)
            manifest.update(status="running", runtime=backend.runtime, last_started_at=utc_now())
            write_json(manifest_path, manifest)

            chunk_size = config["backend_settings"]["chunk_size"]
            with predictions_path.open("a", encoding="utf-8") as handle:
                for start in range(0, len(samples), chunk_size):
                    current = [s for s in samples[start:start + chunk_size] if s["id"] not in predictions]
                    if not current:
                        continue
                    zoom_options = ({"zoom_threshold": args.zoom_threshold, "zoom_expansion": args.zoom_expansion,
                                     "refinement_context": args.refinement_context, "coarse_predictions": coarse_predictions}
                                    if args.protocol == "coarse-to-fine" else {})
                    records = predict_batch(current, backend, output, args.protocol, args.max_tokens,
                                            prompt_style=getattr(args, "prompt_style", "eomentor"), **zoom_options)
                    for record in records:
                        record.update(schema=SCHEMA, run_fingerprint=fingerprint,
                                      runtime_segment=len(manifest["runtime_segments"]) - 1)
                        validate_prediction(record, fingerprint, config.get("prompt_style", "eomentor"))

                    handle.write("".join(canonical_json(record) + "\n" for record in records))
                    handle.flush()
                    os.fsync(handle.fileno())
                    for record in records:
                        predictions[record["id"]] = record
                    statuses = dict(Counter(r["status"] for r in records))
                    print(f"[{len(predictions)}/{len(samples)}] chunk@{start} {len(records)} records {statuses}", flush=True)
                    current = []
        manifest.update(status="predictions_complete", predictions_finished_at=utc_now(),
                        predictions_sha256=file_sha(predictions_path), official_result_eligible=False)
        write_json(manifest_path, manifest)
        if args.stage == "predict":
            print(f"Predictions complete. Run --stage score for {output}", flush=True)
            return 0
        metrics, scores = save_metrics(output, manifest, samples, predictions)
        if args.visualize:
            visualize(output, samples, scores, args.visualize)
        manifest.update(status="complete", finished_at=utc_now(), scoring_code_sha256=implementation_digest(),
                        scoring=metrics["scoring"], scoring_comparison_key=metrics["scoring_comparison_key"],
                        official_result_eligible=metrics["official_result_eligible"])
        manifest.pop("last_error", None)
        write_json(manifest_path, manifest)
        write_reports(output, manifest, metrics, args)
    except (Exception, KeyboardInterrupt) as exc:
        manifest.update(status="incomplete", official_result_eligible=False,
                        last_error=f"{type(exc).__name__}: {exc}", updated_at=utc_now())
        write_json(manifest_path, manifest)
        if current:
            with errors_path.open("a", encoding="utf-8") as handle:
                for sample in current:
                    handle.write(canonical_json({"id": sample["id"], "error": str(exc), "time": utc_now()}) + "\n")
        raise
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


def get_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["check", "predict", "score", "all"], default="all")
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--model", type=Path, help="Local model directory. Defaults to models/base/Qwen3.5-4B under the project root.")
    parser.add_argument("--adapters", type=Path, help="Optional LoRA checkpoint to evaluate with its parent model.")
    parser.add_argument("--model-lineage", type=Path,
                        help="Optional provenance manifest for a merged model.")
    parser.add_argument("--datasets", nargs="+", default=["all"], choices=["all", *DATASET_TYPES])
    parser.add_argument("--split", choices=["test", "internal-val", "val"], default="test")
    parser.add_argument("--samples-file", type=Path, help="Validation sample manifest for --split val.")
    parser.add_argument("--val-file", type=Path, help="Validation trajectories for --split internal-val.")
    parser.add_argument("--metadata", type=Path, help="Metadata paired by record ID with --val-file.")
    parser.add_argument("--protocol", choices=["full", "agent", "adaptive", "coarse-to-fine", "oracle-tile"], default="full")
    parser.add_argument("--prompt-style", choices=["eomentor", "zeroshot", "geobox"], default="eomentor",
                        help="Select the EOMentor, zero-shot or GeoBox-R1 prompt.")
    parser.add_argument("--zoom-threshold", type=float, default=0.1, help="Crop when the predicted long edge is below this fraction of the image long edge.")
    parser.add_argument("--zoom-expansion", type=float, default=3.0, help="Expansion factor for the first predicted box.")
    parser.add_argument("--refinement-context", choices=["neutral", "coarse-cue"], default="neutral",
                        help="Context supplied during the refinement pass.")
    parser.add_argument("--coarse-run", type=Path, help="Reuse full-image predictions from a matching completed run.")
    parser.add_argument("--limit", type=int, default=0, help="Number of records per source, sampled deterministically. Zero selects all.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=1024, help="Maximum new tokens per generation turn.")
    parser.add_argument("--backend", choices=["vllm", "hf"], default="vllm",
                        help="Use vLLM for batched decoding or hf for one request at a time.")
    parser.add_argument("--thinking-mode", choices=["on", "off"], default="on",
                        help="Enable or disable the model's thinking prefix.")
    parser.add_argument("--preserve-thinking", choices=["true", "false"], default="true")
    parser.add_argument("--max-attempts", type=int, default=2, help="Maximum failures per record across resumptions.")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--visualize", type=int, default=0, help="Save prediction overlays for the first N records.")
    parser.add_argument("--ledger", type=Path, help="Shared Markdown ledger. Defaults to evaluation/output/results_ledger.md under the project root.")
    parser.add_argument("--no-ledger", action="store_true", help="Write reports only to the run directory.")
    args = parser.parse_args(argv)
    args.preserve_thinking = args.preserve_thinking == "true"
    if bool(args.samples_file) != (args.split == "val"):
        parser.error("--samples-file and --split val must be specified together.")
    if args.limit < 0 or args.max_tokens < 1 or args.max_attempts < 1 or args.visualize < 0:
        parser.error("limit and visualize must be nonnegative. max-tokens and max-attempts must be positive.")
    if (not math.isfinite(args.zoom_threshold) or not 0 < args.zoom_threshold <= 1
            or not math.isfinite(args.zoom_expansion) or args.zoom_expansion < 1):
        parser.error("zoom-threshold must lie in (0,1] and zoom-expansion must be finite and at least 1.")
    if args.coarse_run and args.protocol != "coarse-to-fine":
        parser.error("--coarse-run requires --protocol coarse-to-fine.")
    if args.model_lineage and args.adapters:
        parser.error("Choose either --model-lineage or --adapters.")
    if args.prompt_style in {"zeroshot", "geobox"} and (args.protocol != "full" or args.adapters or args.model_lineage):
        parser.error("The zeroshot and geobox prompts require --protocol full without adapters or model lineage.")
    if "all" in args.datasets and args.datasets != ["all"]:
        parser.error("Select all datasets or list individual dataset names.")
    if len(args.datasets) != len(set(args.datasets)):
        parser.error("Dataset names must be unique.")
    args.datasets = list(DATASET_TYPES) if args.datasets == ["all"] else args.datasets
    args.project_root = args.project_root.resolve()
    args.model = (args.model or args.project_root / "models/base/Qwen3.5-4B").resolve()
    args.output_dir = args.output_dir.resolve()
    if args.adapters:
        args.adapters = args.adapters.resolve()
    if args.model_lineage:
        args.model_lineage = args.model_lineage.resolve()
    if args.ledger:
        args.ledger = args.ledger.resolve()
    if args.coarse_run:
        args.coarse_run = args.coarse_run.resolve()
    return args


def main(argv=None):
    try:
        return evaluate(get_args(argv))
    except KeyboardInterrupt:
        print("Evaluation interrupted. Resume with --resume and the same settings.", file=sys.stderr)
        return 130
    except Exception:
        LOGGER.exception("Evaluation stopped")
        return 2


if __name__ == "__main__":
    sys.exit(main())
