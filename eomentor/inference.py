"""Predict a horizontal or oriented box for one query in an overhead image."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from PIL import Image

from eomentor.grounding.backends import SwiftBackend
from eomentor.grounding.geometry import map_to_full
from eomentor.grounding.protocol import MAX_SOURCE_PIXELS
from eomentor.grounding.rollout import predict_sample
from eomentor.serialization import file_sha


def load_model(model_dir, adapter=None):
    """Load a merged model, optionally with a Look2Box adapter, for repeated predictions."""
    model_dir = Path(model_dir)
    adapter = Path(adapter) if adapter is not None else None
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory does not exist: {model_dir}")
    if adapter is not None and not adapter.is_dir():
        raise FileNotFoundError(f"Adapter directory does not exist: {adapter}")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    options = SimpleNamespace(model=model_dir, adapters=adapter, seed=42, thinking_mode="on",
                              preserve_thinking=True, prompt_style="eomentor")
    return SwiftBackend(options)


def ground_image(backend, image_path, query, box_type="hbb", protocol="adaptive"):
    """Return a prediction in source-image pixels; the backend may be reused across calls."""
    path = Path(image_path)
    if box_type not in {"hbb", "obb"}:
        raise ValueError("box_type must be hbb or obb.")
    if protocol not in {"full", "adaptive"}:
        raise ValueError("protocol must be full or adaptive.")
    if not query.strip():
        raise ValueError("The query must contain a target description.")
    Image.MAX_IMAGE_PIXELS = MAX_SOURCE_PIXELS
    with Image.open(path) as image:
        size = list(image.size)

    # Include content identity because the crop decoder caches source images by path and digest.
    sample = {
        "id": "example", "dataset": "user", "image_path": str(path.resolve()),
        "image_size": size, "query": query, "target_type": box_type,
        "image_identity": {"sha256": file_sha(path)},
    }
    with TemporaryDirectory() as directory:
        record = predict_sample(sample, backend, directory, protocol)
    region = record["crop"]["box_px"] if record["crop"] else None
    box = None
    if record["status"] == "ok":
        box = map_to_full(record["prediction_norm1000"], box_type, size, region)
    return {"status": record["status"], "type": box_type, "image_size": size,
            "box_pixels": box, "crop_window_pixels": region}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Merged model directory or merged SFT parent")
    parser.add_argument("--adapter", type=Path, dest="adapters", help="Optional Look2Box adapter for the SFT parent")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--type", choices=["hbb", "obb"], required=True)
    parser.add_argument("--protocol", choices=["adaptive", "full"], default="adaptive")
    parser.add_argument("--output", type=Path, help="Write a copy of the JSON result to this path")
    args = parser.parse_args(argv)
    if not args.image.is_file():
        parser.error(f"Image does not exist: {args.image}")
    if not args.query.strip():
        parser.error("The query must contain a target description.")
    try:
        model = load_model(args.model, args.adapters)
    except FileNotFoundError as exc:
        parser.error(str(exc))
    result = ground_image(model, args.image, args.query, args.type, args.protocol)
    rendered = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
