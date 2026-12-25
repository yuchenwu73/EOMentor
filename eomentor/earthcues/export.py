"""Export verified records as full-image or crop-assisted grounding conversations."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os

from PIL import Image

from eomentor.grounding.protocol import SYSTEM, ZOOM_TOOL

from .records import (
    ASSETS,
    DATASETS,
    IMG_ROOT,
    OBB_SETS,
    OUT_DIR,
    clean_source_provenance,
    file_sha256,
    image_group_id,
    load_clean,
    load_run_manifest,
    shared_code_hashes,
)
from .routes import ROUTE_SCHEMA_VERSION, verified_routes
from .views import (
    MODEL_IMAGE_MAX_PIXELS,
    integer_crop_box,
    is_small_target,
    resize_zoom_crop,
    select_oracle_tile,
)

Image.MAX_IMAGE_PIXELS = None

SFT_DIR = f"{OUT_DIR}/sft"
CROP_DIR = os.path.join(ASSETS, "crops")
G = 1000


def canonical_obb(poly):
    """Sort vertices around the centroid and start at the topmost vertex so equivalent annotations serialize consistently."""

    cx = sum(p[0] for p in poly) / 4
    cy = sum(p[1] for p in poly) / 4
    pts = sorted(poly, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
    start = min(range(4), key=lambda i: (pts[i][1], pts[i][0]))
    return [pts[(start + i) % 4] for i in range(4)]


def norm(v, size):
    return max(0, min(G, round(v / size * G)))


def hash_frac(key):
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0x100000000


# Group all queries for the same source image into the same split.
def validate_split_groups(train_groups, val_groups):

    overlap = set(train_groups) & set(val_groups)
    if overlap:
        raise ValueError(f"Train and validation share image groups: {sorted(overlap)[:3]}")


# Keep only the Swift training fields and the ID used to trace the example back to its source.
def training_payload(row):

    payload = {"id": row["sft_id"], "messages": row["messages"], "images": row["images"]}
    for key in ("objects", "tools"):
        if key in row:
            payload[key] = row[key]
    return payload


# A cue-supervised trajectory must contain evidence in at least one assistant reasoning turn.
def row_has_cot(row):

    return any(
        message.get("role") == "assistant"
        and isinstance(message.get("content"), str)
        and "<think>" in message["content"]
        and "</think>" in message["content"]
        for message in row.get("messages", [])
    )


# Store source-pixel geometry in metadata and the model's normalized coordinates in messages.
def metadata_payload(rec, row, split):

    is_obb = rec["dataset"] in OBB_SETS
    meta = {
        "schema_version": "cueref-sft-metadata-v2",
        "id": row["sft_id"],
        "sample_id": rec["sample_id"],
        "dataset": rec["dataset"],
        "target_type": "obb" if is_obb else "hbb",
        "mode": row["mode"],
        "split": split,
        "image_group_id": image_group_id(rec),
        "perspective": row.get("perspective"),
        "source_image_path": rec["image_path"],
        "source_image_size_px": rec["image_size"],
        "gt_hbb_px": rec["bbox"],
        "model_answer_coordinate_frame": row["answer_coordinate_frame"],
        "answer_image_index": row["answer_image_index"],
    }
    if is_obb:
        meta["gt_obb_px"] = canonical_obb(rec["poly"])
    if row["mode"] == "zoom":
        rx1, ry1, _, _ = row["zoom_region_px"]
        sx, sy = row["crop_scale_xy"]
        meta.update(
            {
                "zoom_policy": row["zoom_policy"],
                "zoom_region_id": row["zoom_region_id"],
                "crop_box_px": row["zoom_region_px"],
                "crop_size_px": row["crop_size"],
                "crop_scale_xy": row["crop_scale_xy"],
            }
        )
        if is_obb:
            local_poly = [[(x - rx1) * sx, (y - ry1) * sy] for x, y in rec["poly"]]
            meta["gt_obb_crop_px"] = canonical_obb(local_poly)
        else:
            meta["gt_hbb_crop_px"] = row["objects"]["bbox"][0]
    return meta


# Render one phrase per structured cue step, preserving step order.
def render_route(steps, start=1):

    return "\n".join(
        f"Step {start + i} (scope={s['scope']}, cue={s['cue']}, action={s['action']}): "
        f"{s['evidence'].strip().rstrip('.')}."
        for i, s in enumerate(steps)
    )


# Use a separate hash stream for choosing a verified route and for sampling direct-answer examples.
def pick_route(rec, routes):

    return routes[int(hash_frac(rec["sample_id"] + "#persp") * len(routes)) % len(routes)]


# Return the saved crop path, its dimensions and the scale on each axis.
def make_crop(rec, region, min_side=512, max_side=1024):

    os.makedirs(CROP_DIR, exist_ok=True)
    rx1, ry1, rx2, ry2 = region
    tag = hashlib.sha256(
        f"resize-v3|min={min_side}|max={max_side}|"
        f"max_pixels={MODEL_IMAGE_MAX_PIXELS}|{rec['image_path']}|"
        f"{rx1:.1f},{ry1:.1f},{rx2:.1f},{ry2:.1f}".encode()
    ).hexdigest()[:16]
    path = os.path.join(CROP_DIR, f"{tag}.jpg")
    if not os.path.exists(path):
        im = Image.open(os.path.join(IMG_ROOT, rec["image_path"])).convert("RGB")
        crop = im.crop((rx1, ry1, rx2, ry2))
        crop, _ = resize_zoom_crop(crop, min_side=min_side, max_side=max_side)
        crop.save(path + ".tmp", format="JPEG", quality=92)
        os.replace(path + ".tmp", path)
    with Image.open(path) as c:
        cw, ch = c.size
    return path, (cw, ch), (cw / max(rx2 - rx1, 1e-6), ch / max(ry2 - ry1, 1e-6))


# Swift fills the HBB placeholder. Serialize the eight OBB coordinates in vertex order.
def target_text(rec, is_obb, poly=None, size=None):

    W, H = size if size else rec["image_size"]
    if is_obb:
        g = []
        for x, y in canonical_obb(poly if poly else rec["poly"]):
            g += [norm(x, W), norm(y, H)]
        return f"<answer><obb>{json.dumps(g)}</obb></answer>", g
    return "<answer><hbb><bbox></hbb></answer>", None


# A missing route requests a direct answer with no reasoning block.
def build_row(rec, route, mode, use_zoom=False):

    ds = rec["dataset"]
    is_obb = ds in OBB_SETS
    W, H = rec["image_size"]
    task = "obb" if is_obb else "hbb"
    img = os.path.join(IMG_ROOT, rec["image_path"])
    x1, y1, x2, y2 = rec["bbox"]

    row = {
        "schema_version": "cueref-sft-v2",
        "target_type": task,
        "coordinate_frame": "norm1000",
        "coordinate_scale": G,
        "answer_coordinate_frame": "full_image_norm1000",
        "answer_image_index": 0,
        "gt_hbb": [norm(x1, W), norm(y1, H), norm(x2, W), norm(y2, H)],
        "sample_id": rec["sample_id"],
        "dataset": ds,
        "mode": mode,
        "image_group_id": image_group_id(rec),
        "perspective": route["anchor"] if route else None,
        "image_size": [W, H],
        "images": [img],
    }

    if not use_zoom:
        user = f"<image>\nQuery: {rec['question'].strip()}\nOutput type: {task}\nMode: {mode}"
        ans, gobb = target_text(rec, is_obb)
        if gobb is not None:
            row["gt_obb"] = gobb
        if not is_obb:
            row["objects"] = {"ref": [], "bbox": [[x1, y1, x2, y2]]}
        think = f"<think>\n{render_route(route['steps'])}\n</think>\n\n" if route else ""
        row["messages"] = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
            {"role": "assistant", "content": think + ans},
        ]
        return row

    if not route or route.get("anchor") == "location":
        raise ValueError("zoom_requires_non_location_anchor")
    tile = select_oracle_tile(rec)
    if tile is None:
        raise ValueError("no_fixed_tile_contains_target")
    region = integer_crop_box(tile["bbox"], rec["image_size"])
    crop_path, (cw, ch), (sx, sy) = make_crop(rec, region)
    rx1, ry1 = region[0], region[1]
    loc = [(x1 - rx1) * sx, (y1 - ry1) * sy, (x2 - rx1) * sx, (y2 - ry1) * sy]
    lpoly = [[(px - rx1) * sx, (py - ry1) * sy] for px, py in rec["poly"]]

    ans, gobb = target_text(rec, is_obb, poly=lpoly, size=(cw, ch))
    if gobb is not None:
        row["gt_obb_local"] = gobb
        row["gt_obb"] = [v for x, y in canonical_obb(rec["poly"]) for v in (norm(x, W), norm(y, H))]
    else:
        row["objects"] = {"ref": [], "bbox": [loc], "image_id": [1]}
        row["gt_hbb_local"] = [norm(loc[0], cw), norm(loc[1], ch), norm(loc[2], cw), norm(loc[3], ch)]

    if len(route["steps"]) == 2 and route["steps"][0].get("scope") != "object":
        first = {**route["steps"][0], "action": "zoom"}
    else:
        first = {"scope": "region", "cue": "location", "action": "zoom", "evidence": tile["evidence"]}
    last = {**route["steps"][-1], "scope": "object", "action": "emit"}

    row["images"] = [img, crop_path]
    row["tools"] = ZOOM_TOOL
    row["mode"] = "zoom"
    row["answer_coordinate_frame"] = "returned_crop_norm1000"
    row["answer_image_index"] = 1
    row["zoom_policy"] = "supervised_fixed_overlapping_tiles"
    row["zoom_region_id"] = tile["region_id"]
    row["zoom_region_px"] = [round(v, 2) for v in region]
    row["crop_size"] = [cw, ch]
    row["crop_scale_xy"] = [sx, sy]
    user = f"<image>\nQuery: {rec['question'].strip()}\nOutput type: {task}\nMode: zoom"
    row["messages"] = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
        {"role": "assistant", "content": f"<think>\n{render_route([first])}\n</think>\n"},
        {
            "role": "tool_call",
            "content": json.dumps({"name": "crop_zoom", "arguments": {"region_id": tile["region_id"]}}),
        },
        {
            "role": "tool_response",
            "content": json.dumps(
                {
                    "images": "<image>",
                    "status": "success",
                    "region_id": tile["region_id"],
                    "coordinate_frame": "returned_crop_norm1000",
                }
            ),
        },
        {"role": "assistant", "content": f"<think>\n{render_route([last], start=2)}\n</think>\n\n{ans}"},
    ]
    return row


def verified_run_fingerprint(dataset, input_dir=OUT_DIR):
    try:
        manifest = load_run_manifest(os.path.join(input_dir, f"verified_{dataset}.run.json"))
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    return manifest["run_fingerprint"]


# Check each source's verification output before admitting its records to the export.
def iter_verified_records(datasets, limit=0, input_dir=OUT_DIR):

    for ds in datasets:
        path = os.path.join(input_dir, f"verified_{ds}.jsonl")
        if not os.path.exists(path):
            raise SystemExit(
                f"Missing verified records at {path}. Run python -m eomentor.earthcues.verify first."
            )
        run_fingerprint = verified_run_fingerprint(ds, input_dir)
        n_ds = 0
        with open(path, encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                if limit and n_ds >= limit:
                    break
                rec = json.loads(line)
                try:
                    rec["routes"] = verified_routes(rec)
                except ValueError as e:
                    raise SystemExit(f"{path}:{lineno} invalid verified training record: {e}") from e
                if rec.get("dataset") != ds:
                    raise SystemExit(f"{path}:{lineno} dataset={rec.get('dataset')}, expected {ds}")
                if rec.get("provenance", {}).get("run_fingerprint") != run_fingerprint:
                    raise SystemExit(f"{path}:{lineno} verified run fingerprint mismatch")
                n_ds += 1
                yield rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument(
        "--direct-only-datasets",
        nargs="*",
        default=[],
        help="Export direct-answer examples from these additional clean datasets",
    )
    ap.add_argument(
        "--direct-fallback-clean",
        action="store_true",
        help="Export failed clean records as additional direct-answer examples",
    )
    ap.add_argument(
        "--all-perspectives",
        action="store_true",
        help="Export one example per verified route instead of one per record",
    )
    ap.add_argument(
        "--direct-ratio", type=float, default=0.2, help="Fraction of extra direct-answer demonstrations"
    )
    ap.add_argument(
        "--require-cot",
        action="store_true",
        help="Require a reasoning block on every exported route trajectory",
    )
    ap.add_argument(
        "--zoom",
        action="store_true",
        help="Generate fixed-window crop demonstrations for eligible small targets",
    )
    ap.add_argument("--limit", type=int, default=0, help="Maximum number of records per dataset")
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--out-prefix", default="earthcues")
    ap.add_argument(
        "--input-dir", default=OUT_DIR, help="Input directory with verified routes and run manifests"
    )
    ap.add_argument(
        "--output-dir", default=SFT_DIR, help="Output directory for trajectories, metadata and manifests"
    )
    ap.add_argument(
        "--look2box-release",
        action="store_true",
        help="Also save the original verified records assigned to SFT training in full/train.jsonl",
    )
    args = ap.parse_args()
    if args.look2box_release and (
        args.direct_ratio != 0
        or args.all_perspectives
        or args.direct_only_datasets
        or args.direct_fallback_clean
    ):
        ap.error("Use --look2box-release with --direct-ratio 0 and one verified example per record.")

    if not 0 <= args.direct_ratio <= 1:
        raise SystemExit("--direct-ratio must be in [0, 1]")
    if not 0 <= args.val_frac < 1:
        raise SystemExit("--val-frac must be in [0, 1)")
    if os.path.basename(args.out_prefix) != args.out_prefix:
        raise SystemExit("--out-prefix must be a filename prefix")
    unknown = (set(args.datasets) | set(args.direct_only_datasets)) - set(DATASETS)
    if unknown:
        raise SystemExit(f"Unknown datasets: {sorted(unknown)}")
    overlap = set(args.datasets) & set(args.direct_only_datasets)
    if overlap:
        raise SystemExit(f"Route and direct-only datasets overlap: {sorted(overlap)}")
    if args.require_cot and (
        args.direct_ratio != 0 or args.direct_only_datasets or args.direct_fallback_clean
    ):
        raise SystemExit("--require-cot requires --direct-ratio 0 and no direct-only or fallback examples")

    os.makedirs(args.output_dir, exist_ok=True)
    all_path = os.path.join(args.output_dir, f"{args.out_prefix}_all.jsonl")
    train_path = os.path.join(args.output_dir, f"{args.out_prefix}_train.jsonl")
    val_path = os.path.join(args.output_dir, f"{args.out_prefix}_val.jsonl")
    metadata_path = os.path.join(args.output_dir, f"{args.out_prefix}_metadata.jsonl")
    split_path = os.path.join(args.output_dir, f"{args.out_prefix}_split_manifest.json")
    all_tmp, train_tmp, val_tmp = all_path + ".tmp", train_path + ".tmp", val_path + ".tmp"
    metadata_tmp = metadata_path + ".tmp"
    temporary_files = [all_tmp, train_tmp, val_tmp, metadata_tmp]
    if args.look2box_release:
        release_dir = os.path.join(args.output_dir, "full")
        os.makedirs(release_dir, exist_ok=True)
        mining_path = os.path.join(release_dir, "train.jsonl")
        if os.path.exists(mining_path):
            ap.error(f"Choose a fresh release directory; {mining_path} already exists.")
        mining_tmp = mining_path + ".tmp"
        temporary_files.append(mining_tmp)
    st = {
        "train": 0,
        "val": 0,
        "route": 0,
        "direct": 0,
        "direct_fallback": 0,
        "direct_only": 0,
        "zoom": 0,
        "zoom_fallback": 0,
        "zoom_fallback_reasons": {},
        "persp": {},
    }
    split_groups = {"train": set(), "val": set()}
    split_ids = {"train": set(), "val": set()}
    sft_ids = set()
    verified_sample_ids = {dataset: set() for dataset in args.datasets}

    def write_row(rec, row, split, target):
        if args.require_cot and not row_has_cot(row):
            raise ValueError(f"Missing reasoning block: {row.get('sft_id', rec['sample_id'])}")
        sft_id = row["sft_id"]
        if sft_id in sft_ids:
            raise ValueError(f"Duplicate sft_id: {sft_id}")
        sft_ids.add(sft_id)
        split_ids[split].add(sft_id)
        line = json.dumps(training_payload(row), ensure_ascii=False) + "\n"
        fall.write(line)
        target.write(line)
        fmeta.write(json.dumps(metadata_payload(rec, row, split), ensure_ascii=False) + "\n")
        st[split] += 1

    try:
        with (
            open(all_tmp, "w", encoding="utf-8") as fall,
            open(train_tmp, "w", encoding="utf-8") as ftr,
            open(val_tmp, "w", encoding="utf-8") as fva,
            open(metadata_tmp, "w", encoding="utf-8") as fmeta,
            open(mining_tmp, "w", encoding="utf-8") if args.look2box_release else nullcontext() as mining,
        ):
            for r in iter_verified_records(args.datasets, args.limit, args.input_dir):
                verified_sample_ids[r["dataset"]].add(r["sample_id"])
                routes = r["routes"]

                split = "val" if hash_frac(image_group_id(r)) < args.val_frac else "train"
                if mining is not None and split == "train":
                    if r.get("split", "train") != "train":
                        raise ValueError(f"Unexpected source split for {r['sample_id']}")
                    if r.get("target_output_type") not in {"hbb", "obb"}:
                        raise ValueError(f"Missing grounding geometry for {r['sample_id']}")
                    full_record = {"id": r["sample_id"], "split": "train", "original_verified_record": r}
                    mining.write(json.dumps(full_record, ensure_ascii=False) + "\n")
                f = fva if split == "val" else ftr
                split_groups[split].add(image_group_id(r))
                if args.all_perspectives:
                    chosen = routes
                elif args.zoom and is_small_target(r):
                    compatible = [route for route in routes if route.get("anchor") != "location"]
                    chosen = [pick_route(r, compatible or routes)]
                else:
                    chosen = [pick_route(r, routes)]
                for route in chosen:
                    tile = select_oracle_tile(r) if args.zoom and is_small_target(r) else None
                    if not args.zoom:
                        assignment = "not_requested"
                    elif not is_small_target(r):
                        assignment = "not_small_target"
                    elif route.get("anchor") == "location":
                        assignment = "fallback_no_nonlocation_route"
                    elif tile is None:
                        assignment = "fallback_no_containing_tile"
                    else:
                        assignment = "fixed_tile"
                    z = assignment == "fixed_tile"
                    if assignment.startswith("fallback_"):
                        st["zoom_fallback"] += 1
                        st["zoom_fallback_reasons"][assignment] = (
                            st["zoom_fallback_reasons"].get(assignment, 0) + 1
                        )
                    row = build_row(r, route, "route", use_zoom=z)
                    row["zoom_assignment"] = assignment
                    row["sft_id"] = f"{r['sample_id']}::{row['mode']}::{route['anchor']}"
                    write_row(r, row, split, f)
                    st["route"] += 1
                    st["zoom"] += bool(z)
                    st["persp"][route["anchor"]] = st["persp"].get(route["anchor"], 0) + 1

                if hash_frac(r["sample_id"] + "#direct") < args.direct_ratio:
                    row = build_row(r, None, "direct")
                    row["sft_id"] = f"{r['sample_id']}::direct"
                    write_row(r, row, split, f)
                    st["direct"] += 1

            def write_clean_direct(dataset, *, missing_only):
                rows = load_clean(dataset, args.limit)
                for rec in rows:
                    if missing_only and rec["sample_id"] in verified_sample_ids[dataset]:
                        continue
                    split = "val" if hash_frac(image_group_id(rec)) < args.val_frac else "train"
                    target = fva if split == "val" else ftr
                    split_groups[split].add(image_group_id(rec))
                    row = build_row(rec, None, "direct")
                    row["sft_id"] = f"{rec['sample_id']}::direct"
                    write_row(rec, row, split, target)
                    st["direct"] += 1
                    key = "direct_fallback" if missing_only else "direct_only"
                    st[key] += 1

            if args.direct_fallback_clean:
                for dataset in args.datasets:
                    write_clean_direct(dataset, missing_only=True)
            for dataset in args.direct_only_datasets:
                write_clean_direct(dataset, missing_only=False)
        validate_split_groups(split_groups["train"], split_groups["val"])
    except BaseException:
        for path in temporary_files:
            if os.path.exists(path):
                os.unlink(path)
        raise
    st["all"] = st["train"] + st["val"]
    if st["all"] != len(sft_ids):
        raise RuntimeError("Inconsistent record counts across splits")
    split_manifest = {
        "schema_version": "cueref-sft-split-v2",
        "split_unit": "dataset+image_path",
        "split_method": "sha256(image_group_id)<val_frac",
        "val_frac": args.val_frac,
        "train_image_group_ids": sorted(split_groups["train"]),
        "val_image_group_ids": sorted(split_groups["val"]),
        "train_ids": sorted(split_ids["train"]),
        "val_ids": sorted(split_ids["val"]),
        "records": {"all": st["all"], "train": st["train"], "val": st["val"]},
    }
    split_tmp = split_path + ".tmp"
    with open(split_tmp, "w", encoding="utf-8") as f:
        json.dump(split_manifest, f, ensure_ascii=False, indent=2)
    os.replace(all_tmp, all_path)
    os.replace(train_tmp, train_path)
    os.replace(val_tmp, val_path)
    os.replace(metadata_tmp, metadata_path)
    os.replace(split_tmp, split_path)
    total = sum(st["persp"].values()) or 1
    print(json.dumps({k: v for k, v in st.items() if k != "persp"}, ensure_ascii=False))
    print(
        "Cue categories:",
        {k: f"{v / total:.1%}" for k, v in sorted(st["persp"].items(), key=lambda x: -x[1])},
    )
    manifest = {
        "schema_version": "cueref-sft-manifest-v2",
        "route_schema_version": ROUTE_SCHEMA_VERSION,
        "source_run_fingerprints": {
            ds: verified_run_fingerprint(ds, args.input_dir) for ds in args.datasets
        },
        "datasets": args.datasets + args.direct_only_datasets,
        "route_datasets": args.datasets,
        "direct_only_datasets": args.direct_only_datasets,
        "direct_fallback_clean": args.direct_fallback_clean,
        "direct_only_clean_sources": {ds: clean_source_provenance(ds) for ds in args.direct_only_datasets},
        "all_perspectives": args.all_perspectives,
        "direct_ratio": args.direct_ratio,
        "require_cot": args.require_cot,
        "zoom": args.zoom,
        "val_frac": args.val_frac,
        "split_unit": "dataset+image_path",
        "primary_training_file": all_path,
        "code_sha": {
            "builder": file_sha256(__file__),
            **shared_code_hashes(),
        },
        "stats": st,
        "outputs": {
            "all": all_path,
            "train": train_path,
            "val": val_path,
            "metadata": metadata_path,
            "split_manifest": split_path,
        },
        "output_sha256_20": {
            "all": file_sha256(all_path),
            "train": file_sha256(train_path),
            "val": file_sha256(val_path),
            "metadata": file_sha256(metadata_path),
            "split_manifest": file_sha256(split_path),
        },
        "student_model": "Qwen/Qwen3.5-4B",
        "student_max_pixels": MODEL_IMAGE_MAX_PIXELS,
        "crop_render_policy": "resize-v4_long_side_1024_and_max_pixels_1003520",
    }
    if args.look2box_release:
        os.replace(mining_tmp, mining_path)
        manifest["outputs"]["look2box_train"] = mining_path
        manifest["output_sha256_20"]["look2box_train"] = file_sha256(mining_path)
    manifest_path = os.path.join(args.output_dir, f"{args.out_prefix}_manifest.json")
    manifest_tmp = manifest_path + ".tmp"
    with open(manifest_tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    os.replace(manifest_tmp, manifest_path)
    print("Wrote", all_path, train_path, val_path, metadata_path, split_path)


if __name__ == "__main__":
    main()
