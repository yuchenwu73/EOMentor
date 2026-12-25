#!/usr/bin/env python3
"""Compatibility entry point for scripts using the original evaluator path."""
# ruff: noqa: F401
import sys
from pathlib import Path

# The checkout is importable even when this file is run from a different directory.
if (_checkout := str(Path(__file__).resolve().parents[1])) not in sys.path:
    sys.path.insert(0, _checkout)

# isort: off
from eomentor.evaluation import cli
from eomentor.evaluation.cli import evaluate, evaluate_locked
from eomentor.evaluation.artifacts import (
    canonical_json, digest, file_sha, implementation_digest, read_jsonl, reject_constant,
    strict_json, unique_object, utc_now, write_json,
)
from eomentor.grounding.backends import (
    IMAGE_TOKENS, INFERENCE_ENV, VLLM_SETTINGS, SwiftBackend, VllmBackend,
    configure_engine_template, make_backend, reply_record, single_visible_gpu, template_settings,
)
from eomentor.grounding.geometry import (
    EPS, GEOS_VERSION, IOU_CONTRACT, SHAPELY_VERSION, TILE_PATTERN, box_polygon, centroid_sorted,
    convex_traversal, cross, iou, map_to_full, scoring_contract, tile_box,
)
from eomentor.evaluation.lineage import (
    MERGED_LINEAGE_KIND, checkpoint_signature, model_lineage_signature,
)
from eomentor.evaluation.metrics import TERMINAL_STATUSES, score_prediction, summarize
from eomentor.evaluation.prediction_store import (
    load_coarse_reference, read_predictions, validate_coarse_to_fine, validate_prediction,
)
from eomentor.grounding.protocol import (
    MAX_PIXELS,
    MAX_SOURCE_PIXELS,
    SYSTEM,
    SYSTEM_ZEROSHOT,
    ZOOM_TOOL,
    answer_parser,
    build_request,
    geobox_prompt,
    parse_answer,
    parse_geobox_answer,
    parse_tool_call,
    typed_route_valid,
)
from eomentor.grounding.rollout import (
    append_tool_result,
    oracle_tile,
    predict_batch,
    predict_coarse_to_fine,
    predict_sample,
    predicted_crop_call,
    predicted_tile,
    render_crop,
    source_rgb,
)
from eomentor.evaluation.records import (
    DATASET_TYPES, image_path, invalid_gt_report, load_samples, raw_samples,
)
from eomentor.evaluation.reporting import (
    ROW_HEADER, append_ledger, metric_row, overlap_key, percent, render_markdown, run_identity,
    save_metrics, visualize, wide_table, write_reports,
)
from eomentor.evaluation.run_config import SCHEMA, comparison_key, run_config


# isort: on

PROJECT = Path(_checkout)

def _arguments(argv):
    args = list(sys.argv[1:] if argv is None else argv)
    if not any(arg == "--project-root" or arg.startswith("--project-root=") for arg in args):
        args.extend(["--project-root", str(PROJECT)])
    return args


def get_args(argv=None):
    return cli.get_args(_arguments(argv))


def main(argv=None):
    return cli.main(_arguments(argv))


if __name__ == "__main__":
    sys.exit(main())
