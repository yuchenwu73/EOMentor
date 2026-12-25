"""Prepare SFT trajectories with an empty rationale and coarse crop demonstrations."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile

from PIL import Image

from eomentor.earthcues.records import ASSETS, file_sha256_full
from eomentor.earthcues.views import fixed_tiles, resize_zoom_crop
from eomentor.grounding.geometry import tile_box
from eomentor.grounding.protocol import ZOOM_TOOL


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


# Compare area and center distance only for G2 or G4 windows containing the entire target.
def choose_window(size, box):

    (x, y, u, v) = box
    candidates = []
    for t in fixed_tiles(size):
        if not t["region_id"].startswith(("G4_", "G2_")):
            continue
        (a, b, c, d) = t["bbox"]
        if a <= x and b <= y and (c >= u) and (d >= v):
            candidates.append(
                ((c - a) * (d - b), ((a + c - x - u) / 2) ** 2 + ((b + d - y - v) / 2) ** 2, t["region_id"])
            )
    if not candidates:
        raise ValueError("No eligible coarse window contains the entire target")
    return min(candidates)[2]


# Express the target in the actual integer crop: retain pixels for HBB and normalize OBB vertices to 0–1000.
def coordinates(meta, box, size):

    (a, b, c, d) = box
    (w, h) = size
    if meta["target_type"] == "hbb":
        (x, y, u, v) = meta["gt_hbb_px"]
        return [(x - a) * w / (c - a), (y - b) * h / (d - b), (u - a) * w / (c - a), (v - b) * h / (d - b)]
    values = []
    for x, y in meta["gt_obb_px"]:
        nx = round((x - a) * 1000 / (c - a))
        ny = round((y - b) * 1000 / (d - b))
        if not 0 <= nx <= 1000 or not 0 <= ny <= 1000:
            raise ValueError("Oriented box lies outside the crop")
        if (
            abs(a + nx * (c - a) / 1000 - x) > (c - a) / 2000 + 1e-08
            or abs(b + ny * (d - b) / 1000 - y) > (d - b) / 2000 + 1e-08
        ):
            raise ValueError("Oriented-box coordinate round trip failed")
        values.extend([nx, ny])
    return values


def validate(row, meta):
    if not row.get("tools"):
        raise ValueError("Missing crop tool declaration")
    for message in row["messages"]:
        if message["role"] == "assistant":
            match = re.match("<think>(.*?)</think>", message["content"], re.S)
            if match is None or match.group(1).strip():
                raise ValueError("No rationale examples require empty thinking text")
    if not any((m["role"] == "user" and m["content"].endswith("Mode: route") for m in row["messages"])):
        raise ValueError("Unexpected No rationale user prompt")
    calls = [m for m in row["messages"] if m["role"] == "tool_call"]
    if len(calls) > 1:
        raise ValueError("Trajectory contains multiple tool calls")
    if not calls:
        return None
    call = json.loads(calls[0]["content"])
    rid = call["arguments"]["region_id"]
    if call["name"] != "crop_zoom" or rid != meta["zoom_region_id"]:
        raise ValueError("Crop action disagrees with source metadata")
    box = tile_box(meta["source_image_size_px"], rid)
    if list(box) != meta["crop_box_px"]:
        raise ValueError("Crop bounds disagree with source metadata")
    (x, y, u, v) = meta["gt_hbb_px"]
    if not box[0] <= x <= u <= box[2] or not box[1] <= y <= v <= box[3]:
        raise ValueError("Source crop truncates the training target")
    with Image.open(row["images"][1]) as im:
        if list(im.size) != meta["crop_size_px"]:
            raise ValueError("Source crop dimensions disagree with metadata")
        values = coordinates(meta, box, im.size)
    if meta["target_type"] == "hbb":
        if row["objects"].get("image_id") != [1] or any(
            (abs(a - b) > 1e-06 for (a, b) in zip(row["objects"]["bbox"][0], values))
        ):
            raise ValueError("Source HBB coordinates disagree with metadata")
    else:
        old = json.loads(re.search("<obb>(.*?)</obb>", row["messages"][-1]["content"]).group(1))
        (w, h) = meta["crop_size_px"]
        historical = [
            round(value / dimension * 1000)
            for point in meta["gt_obb_crop_px"]
            for (value, dimension) in zip(point, (w, h))
        ]
        if old != historical:
            raise ValueError("Source OBB coordinates disagree with metadata")
    return rid


def normalize_trajectory(row):
    """Keep tool actions and answers while removing cue supervision from assistant turns."""
    # Keep the original tool actions, role order and answer placeholders while emptying the assistant's reasoning text.
    row = copy.deepcopy(row)
    sample_id, mode, _ = row["id"].split("::")
    if mode not in {"zoom", "route"}:
        raise ValueError(f"Expected a verified cue example, got {row['id']!r}")
    users = [message for message in row["messages"] if message["role"] == "user"]
    if len(users) != 1 or not re.search(r"\nMode: (route|zoom)\s*$", users[0]["content"]):
        raise ValueError(f"Invalid grounding request in {row['id']}")
    users[0]["content"] = re.sub(r"\nMode: (route|zoom)\s*$", "\nMode: route", users[0]["content"])
    row["tools"] = copy.deepcopy(ZOOM_TOOL)
    for message in row["messages"]:
        if message["role"] == "assistant":
            answer = re.sub(r"<think>.*?</think>\s*", "", message["content"], flags=re.DOTALL).strip()
            if answer and not re.fullmatch(r"<answer>.*</answer>", answer, flags=re.DOTALL):
                raise ValueError(f"Unexpected assistant supervision in {row['id']}")
            message["content"] = "<think>\n\n</think>\n\n" + answer
    row["id"] = f"{sample_id}::{mode}::direct_full"
    return row


def prepare_row(row, meta, stage, output):
    row = normalize_trajectory(row)
    rid = validate(row, meta)
    if not rid or rid.startswith(("G2_", "G4_")):
        return row
    image_path = row["images"][0]
    with Image.open(image_path) as source:
        if list(source.size) != meta["source_image_size_px"]:
            raise ValueError(f"Source dimensions changed: {image_path}")
        # A new crop changes the tool arguments, crop image and target coordinate frame together.
        new = choose_window(source.size, meta["gt_hbb_px"])
        box = tile_box(source.size, new)
        name = hashlib.sha256(f"{image_path}|{new}|512|1024|1003520".encode()).hexdigest()[:24] + ".jpg"
        dest = stage / "crops" / name
        if not dest.exists():
            crop, _ = resize_zoom_crop(
                source.convert("RGB").crop(box), min_side=512, max_side=1024, max_pixels=1003520
            )
            crop.save(dest, format="JPEG", quality=92)
    with Image.open(dest) as crop:
        values = coordinates(meta, box, crop.size)
    row["images"][1] = str(output / "crops" / name)
    for message in row["messages"]:
        if message["role"] in {"tool_call", "tool_response"}:
            payload = json.loads(message["content"])
            target = payload["arguments"] if message["role"] == "tool_call" else payload
            target["region_id"] = new
            message["content"] = json.dumps(payload)
    if meta["target_type"] == "hbb":
        row["objects"]["bbox"] = [values]
    else:
        answer = row["messages"][-1]
        answer["content"] = re.sub(r"<obb>.*?</obb>", f"<obb>{json.dumps(values)}</obb>", answer["content"])
    return row


def prepare(source, metadata_path, output, prefix):
    """Stage the complete export and validate its inputs again before publishing the generated training files."""
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    paths = {s: source / f"{prefix + '_' if prefix else ''}{s}.jsonl" for s in ("train", "val")}
    hashes = {str(p): file_sha256_full(p) for p in [*paths.values(), metadata_path]}
    manifest_path = source / f"{prefix}_manifest.json"
    if prefix and manifest_path.is_file():
        expected = json.loads(manifest_path.read_text(encoding="utf-8"))["output_sha256_20"]
        for key, path in {**paths, "metadata": metadata_path}.items():
            if hashes[str(path)][:20] != expected[key]:
                raise ValueError(f"Source checksum mismatch: {path}")
    metadata = {}
    for item in read_jsonl(metadata_path):
        key = item["sample_id"]
        if key in metadata:
            raise ValueError(f"Duplicate metadata for {key}. Export one route per record.")
        metadata[key] = item
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=output.parent, prefix=".earthcues-sft-"))
    try:
        (stage / "crops").mkdir()
        counts = {}
        seen = set()
        for split, path in paths.items():
            count = 0
            with (stage / f"{split}.jsonl").open("w", encoding="utf-8") as dest:
                for row in read_jsonl(path):
                    key = row["id"].split("::", 1)[0]
                    meta = metadata[key]
                    if key in seen or meta["split"] != split:
                        raise ValueError(f"Duplicate record or split mismatch: {key}")
                    for index, raw_path in enumerate(row["images"]):
                        media = Path(raw_path)
                        if not media.is_file():
                            media = (
                                Path(ASSETS) / "images" / meta["source_image_path"]
                                if index == 0
                                else Path(ASSETS) / "crops" / media.name
                            )
                        if not media.is_file():
                            raise FileNotFoundError(f"Cannot locate media for {key}: {raw_path}")
                        row["images"][index] = str(media.absolute())
                    with Image.open(row["images"][0]) as image:
                        if list(image.size) != meta["source_image_size_px"]:
                            raise ValueError(f"Unexpected image dimensions: {key}")
                    ready = prepare_row(row, meta, stage, output)
                    dest.write(json.dumps(ready, ensure_ascii=False) + "\n")
                    seen.add(key)
                    count += 1
            counts[split] = count
        if seen != metadata.keys():
            raise ValueError("Some metadata records have no matching train or validation row")
        if any(file_sha256_full(path) != digest for path, digest in hashes.items()):
            raise ValueError("Source data changed during preparation")
        manifest = {
            "records": counts,
            "input_sha256": hashes,
            "output_sha256": {split: file_sha256_full(stage / f"{split}.jsonl") for split in paths},
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
        return manifest
    except BaseException:
        shutil.rmtree(stage)
        raise


def main():
    parser = argparse.ArgumentParser(
        description="Prepare the one-epoch No rationale training trajectories."
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        required=True,
        help="Directory containing the exported train and val JSONL files",
    )
    parser.add_argument(
        "--prefix",
        default="earthcues",
        help="Filename prefix. Use an empty string for train.jsonl and val.jsonl.",
    )
    parser.add_argument(
        "--metadata", type=Path, help="Record metadata (default: PREFIX_metadata.jsonl in source directory)"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="New directory for train.jsonl, val.jsonl and coarse crops",
    )
    args = parser.parse_args()
    basename = f"{args.prefix}_metadata.jsonl" if args.prefix else "metadata.jsonl"
    meta = args.metadata or args.source_dir / basename
    result = prepare(args.source_dir, meta, args.output_dir, args.prefix)
    print(json.dumps(result["records"]))


if __name__ == "__main__":
    main()
