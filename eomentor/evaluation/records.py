"""Load the official test records and freeze benchmark samples and source image identity."""
from __future__ import annotations

import re
from pathlib import Path

from eomentor.grounding.geometry import box_polygon
from eomentor.grounding.protocol import MAX_SOURCE_PIXELS

from .artifacts import digest, file_sha, read_jsonl

DATASET_TYPES = {name: "hbb" for name in ("rsvg", "dior_rsvg", "opt_rsvg", "xlrs")}


DATASET_TYPES.update({name: "obb" for name in ("geochat", "vrsbench", "avvg")})


def image_path(project, dataset, name, from_metadata=False):
    name = Path(name)
    if name.is_absolute() or ".." in name.parts:
        raise ValueError(f"Image paths must be relative to data/earthcues_assets/images: {name}")
    base = project / "data/earthcues_assets/images"
    path = base / name if from_metadata else base / dataset / name
    if path.is_file():
        return path

    alternatives = [path.with_suffix(ext) for ext in (".jpg", ".JPG", ".png", ".PNG", ".jpeg")
                    if path.with_suffix(ext).is_file()]
    if len(alternatives) != 1:
        raise ValueError(f"Missing image or ambiguous file extension: {path}")
    return alternatives[0]


def raw_samples(args):
    project = args.project_root
    sources = []
    rows = []
    if getattr(args, "samples_file", None):
        if args.split != "val" or args.val_file or args.metadata:
            raise ValueError("Use --samples-file only for val, without --val-file or --metadata.")
        sources.append(args.samples_file)
        required = {"id", "dataset", "target_type", "query", "source_image", "gt_px", "declared_size"}
        for row in read_jsonl(args.samples_file):
            if set(row) != required or DATASET_TYPES.get(row.get("dataset")) != row.get("target_type"):
                raise ValueError("Invalid validation sample fields or source geometry.")
            if not isinstance(row["id"], str) or not row["id"]:
                raise ValueError("Invalid validation sample ID.")
            rows.append(row)
    elif args.split == "val":
        raise ValueError("The val split requires --samples-file.")
    elif args.split == "test":
        if args.val_file or args.metadata:
            raise ValueError("The test split does not accept internal validation metadata.")
        for ds in args.datasets:
            path = project / f"data/earthcues_assets/annotations/{ds}_test.jsonl"
            sources.append(path)
            for row in read_jsonl(path):
                if row.get("dataset") != ds or "question_id" not in row:
                    raise ValueError(f"Annotation source or question ID is inconsistent in {path}.")
                typ = DATASET_TYPES[ds]
                gt = row["bbox"] if typ == "hbb" else [v for point in row["poly"] for v in point]
                rows.append({"id": f"{ds}:test:{row['question_id']}", "dataset": ds, "target_type": typ,
                             "query": row["question"], "source_image": row["image_id"], "gt_px": gt,
                             "declared_size": [row.get("img_w"), row.get("img_h")]})
    else:
        # Explicit file arguments support any EarthCues release layout.
        root = project / "cot_construction/output/v2_full_r11/ablation_matched/bounded"
        val_file = args.val_file or root / "val.jsonl"
        metadata = args.metadata or root / "metadata.jsonl"
        sources.extend([val_file, metadata])
        val_rows = {}
        for row in read_jsonl(val_file):
            if row["id"] in val_rows:
                raise ValueError(f"Duplicate validation ID: {row['id']}")
            val_rows[row["id"]] = row
        seen = set()
        for meta in read_jsonl(metadata):
            sid = meta["id"]
            if sid not in val_rows:
                continue
            if sid in seen or meta["split"] != "val":
                raise ValueError(f"Duplicate ID or non-validation record in metadata: {sid}")
            seen.add(sid)
            ds, typ = meta["dataset"], meta["target_type"]
            if ds not in args.datasets:
                continue
            if DATASET_TYPES[ds] != typ:
                raise ValueError(f"Box type and source disagree in metadata: {sid}")
            users = [m["content"] for m in val_rows[sid]["messages"] if m["role"] == "user"]
            query = re.fullmatch(r"<image>\s*\nQuery: (.*?)\nOutput type: (hbb|obb)\nMode: \w+\s*",
                                 users[0], re.DOTALL) if len(users) == 1 else None
            if query is None or query[2] != typ:
                raise ValueError(f"Invalid validation query or geometry type: {sid}")
            gt = meta["gt_hbb_px"] if typ == "hbb" else [v for p in meta["gt_obb_px"] for v in p]
            rows.append({"id": sid, "dataset": ds, "target_type": typ, "query": query[1],
                         "source_image": meta["source_image_path"], "gt_px": gt,
                         "declared_size": meta["source_image_size_px"]})
        if seen != set(val_rows):
            raise ValueError(f"Metadata is missing {len(set(val_rows) - seen)} validation IDs.")
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Evaluation record IDs must be unique.")
    selected = []
    for ds in args.datasets:
        candidates = [r for r in rows if r["dataset"] == ds]
        if not candidates:
            raise ValueError(f"This split has no records for {ds}.")
        if args.limit:
            # Hash-ranked IDs give a repeatable per-source subset regardless of annotation file order.
            candidates.sort(key=lambda r: digest([args.seed, r["id"]]))
            candidates = candidates[:args.limit]
        selected.extend(candidates)
    return selected, sources


def invalid_gt_report(samples):
    """Report invalid source annotations while retaining their records in the official denominator."""
    return [{"id": s["id"], "dataset": s["dataset"], "gt_px": s["gt_px"], "reason": s["gt_issue"]}
            for s in samples if not s["gt_valid"]]


def load_samples(args):
    """Freeze query records separately and verify shared image bytes once per source path."""
    samples, sources = raw_samples(args)

    for row in samples:
        try:
            box_polygon(row["gt_px"], row["target_type"])
            row.update(gt_valid=True, gt_issue=None)
        except ValueError as exc:
            if str(exc) == "bad_coordinates":
                raise ValueError(f"{row['id']}: ground-truth coordinates must be finite.") from exc
            row.update(gt_valid=False, gt_issue=str(exc))
    from PIL import Image


    Image.MAX_IMAGE_PIXELS = MAX_SOURCE_PIXELS
    # Queries may refer to the same underlying image while identifying different targets.
    images = {}
    for row in samples:
        if not isinstance(row["query"], str) or not row["query"].strip():
            raise ValueError(f"Empty query: {row['id']}")
        path = image_path(args.project_root, row["dataset"], row["source_image"], args.split in {"internal-val", "val"})
        if path not in images:
            with Image.open(path) as image:
                size = list(image.size)
                if min(size) <= 0 or size[0] * size[1] > MAX_SOURCE_PIXELS:
                    raise ValueError(f"Unsupported source image dimensions {size}: {path}")
                image.verify()
            stat = path.stat()
            images[path] = (size, {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": file_sha(path)})
        size, identity = images[path]
        declared = row.pop("declared_size")
        if any(v is not None for v in declared) and declared != size:
            raise ValueError(f"Declared and decoded sizes differ for {row['id']}: {declared} vs {size}")
        points = box_polygon(row["gt_px"], row["target_type"], strict=False)
        row.update(image_path=str(path), image_size=size, image_identity=identity,
                   image_group_id=digest([row["dataset"], row["source_image"]])[:20],
                   gt_in_frame=all(0 <= x <= size[0] and 0 <= y <= size[1] for x, y in points))
    return samples, {str(path): file_sha(path) for path in sources}
