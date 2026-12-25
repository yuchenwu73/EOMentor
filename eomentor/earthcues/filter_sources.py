"""Filter standardized source-training annotations before proposing visual cues."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

from PIL import Image

from .records import ASSETS, CLEAN, DATASETS, IMG_ROOT, OBB_SETS, file_sha256_full

Image.MAX_IMAGE_PIXELS = None

MIN_SIDE = 2.0
MIN_AREA = 16.0
MAX_COVER = 0.98
COORD_SCALE = 1000
EPS = 1e-9


def normalized_question(question):
    """Case-fold and collapse spaces for comparing expressions."""
    return " ".join(question.casefold().split())


@lru_cache(maxsize=8192)
def img_size(image_id, group_hint):
    """Resolve image dimensions only within the named source dataset."""
    image_dir = group_hint if group_hint in DATASETS else None
    if image_dir is None or not isinstance(image_id, str) or os.path.basename(image_id) != image_id:
        return None
    key = f"{image_dir}/{image_id}"
    path = os.path.join(IMG_ROOT, key)
    if not os.path.isfile(path):
        return None
    try:
        with Image.open(path) as im:
            width, height = im.size
    except (OSError, ValueError):
        return None
    if width <= 0 or height <= 0:
        return None
    return width, height, key


def finite_number(value):
    """Reject boolean and non-finite geometry values."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def finite_nums(values, length):
    return (
        isinstance(values, list) and len(values) == length and all(finite_number(value) for value in values)
    )


def polygon_schema_valid(poly):
    return isinstance(poly, list) and len(poly) == 4 and all(finite_nums(point, 2) for point in poly)


def poly_area(poly):
    """Compute polygon area in source pixels."""
    signed = 0.0
    for index, (x1, y1) in enumerate(poly):
        x2, y2 = poly[(index + 1) % len(poly)]
        signed += x1 * y2 - x2 * y1
    return abs(signed) / 2.0


def polygon_issue(poly):
    """Return a rejection code for repeated vertices, degenerate or nonconvex polygons."""
    if len({(round(x, 6), round(y, 6)) for x, y in poly}) < 4 or poly_area(poly) <= EPS:
        return "zero_area_poly"
    crosses = []
    for index in range(4):
        a, b, c = poly[index], poly[(index + 1) % 4], poly[(index + 2) % 4]
        crosses.append((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
    if any(abs(value) <= EPS for value in crosses):
        return "nonconvex_poly"
    if not (all(value > 0 for value in crosses) or all(value < 0 for value in crosses)):
        return "nonconvex_poly"
    return None


def polygon_key(poly):
    points = tuple((round(x, 2), round(y, 2)) for x, y in poly)
    variants = []
    for sequence in (points, tuple(reversed(points))):
        variants.extend(sequence[index:] + sequence[:index] for index in range(4))
    return min(variants)


def bbox_from_poly(poly):
    xs = [point[0] for point in poly]
    ys = [point[1] for point in poly]
    return [min(xs), min(ys), max(xs), max(ys)]


def quantization_valid(bbox, poly, size, is_obb):
    """Verify that the normalized box retains positive pixel-independent area."""
    width, height = size
    if is_obb:
        normalized = [[round(x / width * COORD_SCALE), round(y / height * COORD_SCALE)] for x, y in poly]
        return polygon_issue(normalized) is None
    x1, y1, x2, y2 = bbox
    return round(x1 / width * COORD_SCALE) < round(x2 / width * COORD_SCALE) and round(
        y1 / height * COORD_SCALE
    ) < round(y2 / height * COORD_SCALE)


def valid_identity(record, group):
    if not isinstance(record, dict):
        return False
    image_id = record.get("image_id")
    question_id = record.get("question_id")
    dataset = record.get("dataset")
    if not isinstance(image_id, str) or not image_id or os.path.basename(image_id) != image_id:
        return False
    if not isinstance(dataset, str) or not dataset.strip():
        return False
    if isinstance(question_id, bool) or not isinstance(question_id, (int, str)):
        return False
    return not isinstance(question_id, str) or bool(question_id.strip())


def check(record, group):
    """Validate one record and canonicalize the retained pixel geometry."""
    if not valid_identity(record, group):
        return "schema_invalid", None

    is_obb = group in OBB_SETS
    bbox = record.get("bbox")
    poly = record.get("poly")
    if is_obb:
        if not polygon_schema_valid(poly):
            return "schema_invalid", None
        issue = polygon_issue(poly)
        if issue:
            return issue, None
    elif not finite_nums(bbox, 4):
        return "schema_invalid", None

    size = img_size(record["image_id"], group)
    if size is None:
        return "image_missing", None
    width, height, image_path = size

    if is_obb:
        # Clamping an out-of-frame vertex would change the shape of the annotated quadrilateral.
        if any(x < 0 or x > width or y < 0 or y > height for x, y in poly):
            return "truncated_obb", None
        final_poly = [[round(x, 2), round(y, 2)] for x, y in poly]
        issue = polygon_issue(final_poly)
        if issue:
            return issue, None
        final_bbox = [round(value, 2) for value in bbox_from_poly(final_poly)]
        truncated = False
    else:
        x1, y1, x2, y2 = bbox
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        cx1, cy1 = max(0.0, x1), max(0.0, y1)
        cx2, cy2 = min(float(width), x2), min(float(height), y2)
        if cx2 <= cx1 or cy2 <= cy1:
            return "outside_image", None
        truncated = (cx1, cy1, cx2, cy2) != (x1, y1, x2, y2)
        final_bbox = [round(cx1, 2), round(cy1, 2), round(cx2, 2), round(cy2, 2)]
        final_poly = [
            [final_bbox[0], final_bbox[1]],
            [final_bbox[2], final_bbox[1]],
            [final_bbox[2], final_bbox[3]],
            [final_bbox[0], final_bbox[3]],
        ]

    box_width = final_bbox[2] - final_bbox[0]
    box_height = final_bbox[3] - final_bbox[1]
    if box_width < MIN_SIDE or box_height < MIN_SIDE or box_width * box_height < MIN_AREA:
        return "tiny_box", None
    if not quantization_valid(final_bbox, final_poly, (width, height), is_obb):
        return "quantization_invalid", None
    if box_width * box_height > MAX_COVER * width * height:
        return "trivial_box", None

    question = record.get("question")
    if not isinstance(question, str):
        return "bad_question", None
    question = question.strip()
    if len(question) < 3 or not any(character.isalpha() for character in question):
        return "bad_question", None

    out = dict(record)
    source_dataset = out.get("dataset")
    out.update(
        {
            "dataset": group,
            "bbox": final_bbox,
            "poly": final_poly,
            "question": question,
            "image_path": image_path,
            "image_size": [width, height],
            "source_annotation_type": "obb" if is_obb else "hbb",
            "target_output_type": "obb" if is_obb else "hbb",
            "valid_polygon": True,
            "truncated": truncated,
        }
    )
    if source_dataset != group:
        out["source_dataset"] = source_dataset
    else:
        out.pop("source_dataset", None)
    # Drop superseded fields so downstream loaders see one truncation convention.
    out.pop("_fixed_oob", None)
    return None, out


def reject_json_constant(value):
    """Reject nonstandard NaN and infinity tokens."""
    raise ValueError(f"non-standard JSON constant: {value}")


def load_source(path):
    """Separate malformed lines from JSON records for the filtering report."""
    records, rejects, total = [], [], 0
    with open(path, encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            total += 1
            try:
                record = json.loads(line, parse_constant=reject_json_constant)
            except (json.JSONDecodeError, ValueError):
                rejects.append(
                    {
                        "source_line": line_number,
                        "raw_line": line.rstrip("\n"),
                        "reject_reason": "malformed_json",
                    }
                )
                continue
            if not isinstance(record, dict):
                rejects.append(
                    {"source_line": line_number, "raw_record": record, "reject_reason": "schema_invalid"}
                )
                continue
            records.append(record)
    return records, rejects, total


def process_dataset(source_path, group):
    """Reject duplicates and conflicting targets after enforcing record-level geometry checks."""
    records, rejects, total = load_source(source_path)
    stats = Counter(total=total)
    for reject in rejects:
        stats[reject["reject_reason"]] += 1

    stage1 = []
    for record in records:
        reason, out = check(record, group)
        if reason:
            rejects.append({**record, "reject_reason": reason})
            stats[reason] += 1
            continue
        stage1.append(out)
        stats["truncated_hbb"] += bool(out["truncated"])
        stats["dataset_label_fixed"] += "source_dataset" in out

    # The OBB duplicate key includes all four vertices because different quadrilaterals can share an envelope.
    seen = set()
    by_image_question = defaultdict(list)
    deduplicated = []
    for record in stage1:
        key = (
            record["image_id"],
            normalized_question(record["question"]),
            tuple(record["bbox"]),
            polygon_key(record["poly"]),
        )
        if key in seen:
            rejects.append({**record, "reject_reason": "exact_duplicate"})
            stats["exact_duplicate"] += 1
            continue
        seen.add(key)
        deduplicated.append(record)
        by_image_question[(record["image_id"], normalized_question(record["question"]))].append(record)

    kept = []
    for record in deduplicated:
        group_records = by_image_question[(record["image_id"], normalized_question(record["question"]))]
        if len(group_records) > 1:
            rejects.append({**record, "reject_reason": "ambiguous_expr"})
            stats["ambiguous_expr"] += 1
        else:
            kept.append(record)
    stats["kept"] = len(kept)
    return stage1, kept, rejects, stats


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Filter training records and record their source checksums."
    )
    parser.add_argument("--datasets", choices=DATASETS, nargs="+", default=DATASETS)
    args = parser.parse_args()
    output = Path(CLEAN)
    if output.exists():
        parser.error(f"Clean annotation directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".clean-", dir=output.parent))
    datasets = {}
    try:
        for name in args.datasets:
            path = Path(ASSETS) / "annotations" / f"{name}_train.jsonl"
            source_hash = file_sha256_full(path)
            _, kept, rejects, stats = process_dataset(path, name)
            clean = stage / f"{name}_train.clean.jsonl"
            reject = stage / f"{name}_train.reject.jsonl"
            write_jsonl(clean, kept)
            write_jsonl(reject, rejects)
            if source_hash != file_sha256_full(path):
                raise ValueError(f"Annotations changed while processing {path}")
            datasets[name] = {
                "source_sha256": source_hash,
                "clean_sha256": file_sha256_full(clean),
                "reject_sha256": file_sha256_full(reject),
                "stats": dict(stats),
            }
            print(f"{name}: {len(kept)} retained, {len(rejects)} rejected")
        manifest = {
            "schema_version": "cueref-clean-manifest-v2",
            "datasets": datasets,
            "filter_script_sha256": file_sha256_full(__file__),
        }
        (stage / "filter_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
    except BaseException:
        shutil.rmtree(stage)
        raise


if __name__ == "__main__":
    main()
