"""Image-disjoint 70/30 stage splitting, mining pools, and routed Look2Box round datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from eomentor.look2box.corrections import VARIANTS, source_balance_weight
from eomentor.look2box.teacher import build_decision_separated_teacher

ROOT = Path.cwd()
SOURCES = ("opt_rsvg", "dior_rsvg", "rsvg", "xlrs", "vrsbench", "geochat", "avvg")
IMAGE_ROOT = "data/earthcues_assets/images/"
SEED = 42

# Role-routed supervision weights.
ROLE_WEIGHTS: dict[str, dict[str, float]] = {
    "vac_obs": {"ce": 1.00, "opsd": 0.55, "coord": 0.0},
    "vac_box": {"ce": 1.00, "opsd": 0.75, "coord": 2.5},
    "gsc_obs": {"ce": 0.50, "opsd": 0.55, "coord": 0.0},
    "gsc_box": {"ce": 1.00, "opsd": 0.75, "coord": 2.5},
    "anchor_obs": {"ce": 0.50, "opsd": 0.55, "coord": 0.0},
    "anchor_box": {"ce": 0.65, "opsd": 0.55, "coord": 1.0},
    "replay_obs": {"ce": 0.65, "opsd": 0.55, "coord": 0.0},
    "replay_box": {"ce": 0.75, "opsd": 0.65, "coord": 1.0},
}


def sha(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def verified_route(record: dict[str, Any]) -> dict[str, Any] | None:
    """Return the first verified cue route whose steps carry non-empty evidence."""
    for route in record.get("routes") or []:
        steps = route.get("steps") or []
        if (
            route.get("semantic_verified")
            and route.get("verified")
            and route.get("relocation_hit")
            and steps
            and all(str(s.get("evidence", "")).strip() for s in steps)
        ):
            return route
    return None


def sample_of(row: dict[str, Any]) -> dict[str, Any]:
    o = row["original_verified_record"]
    gt = o["bbox"] if o["target_output_type"] == "hbb" else [v for p in o["poly"] for v in p]
    return dict(
        id=row["id"],
        dataset=o["dataset"],
        target_type=o["target_output_type"],
        query=o["question"],
        source_image=o["image_path"],
        declared_size=o["image_size"],
        gt_px=gt,
    )


def split_stages(
    records: list[dict[str, Any]],
    *,
    sft_ratio: float = 0.70,
    seed: int = SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition training records per source into image-disjoint D_SFT (70%) and D_L2B (30%)."""
    if not 0.0 < sft_ratio < 1.0:
        raise ValueError("sft_ratio must lie strictly between 0 and 1.")
    by_source: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for rec in records:
        src = rec.get("dataset", "unknown")
        img_key = rec.get("image_path") or rec.get("source_image") or rec.get("image_id")
        if not img_key:
            raise ValueError(f"Record {rec.get('id') or rec.get('sample_id')} lacks an image key.")
        by_source[src][str(img_key)].append(rec)

    rng = random.Random(seed)
    d_sft: list[dict[str, Any]] = []
    d_l2b: list[dict[str, Any]] = []
    for src in sorted(by_source):
        img_groups = sorted(by_source[src].keys())
        rng.shuffle(img_groups)
        cutoff = max(1, round(len(img_groups) * sft_ratio)) if len(img_groups) > 1 else len(img_groups)
        sft_imgs = set(img_groups[:cutoff])
        for img_key in img_groups:
            target = d_sft if img_key in sft_imgs else d_l2b
            target.extend(by_source[src][img_key])
    return d_sft, d_l2b


def build_pool(args) -> None:
    """Build sharded mining manifests from a full verified training release."""
    with Path(args.available_images).open(encoding="utf-8") as stream:
        available = {line.strip() for line in stream if line.strip()}
    full = Path(args.release) / "full/train.jsonl"
    by_source = defaultdict(list)
    with full.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            o = row["original_verified_record"]
            route = verified_route(o)
            if not (o.get("valid_polygon") and route and isinstance(o.get("proposal_view"), dict)):
                continue
            if (
                o["image_path"] not in available
                or not (ROOT / IMAGE_ROOT / o["image_path"]).is_file()
            ):
                continue
            by_source[o["dataset"]].append(
                dict(sample=sample_of(row), route=route, proposal_view=o["proposal_view"])
            )
    pool = []
    for source in SOURCES:
        pool.extend(sorted(by_source[source], key=lambda x: x["sample"]["id"]))
    out = Path(args.output)
    write_jsonl(out / "pool_meta.jsonl", pool)
    write_jsonl(out / "pool_samples.jsonl", [x["sample"] for x in pool])
    for k in range(args.shards):
        write_jsonl(
            out / f"shard{k}.jsonl",
            [x["sample"] for i, x in enumerate(pool) if i % args.shards == k],
        )
    report = dict(
        source_sha256=sha(full),
        pool=len(pool),
        by_source=dict(Counter(x["sample"]["dataset"] for x in pool)),
        shards=args.shards,
        seed=SEED,
    )
    (out / "pool_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False))


def build_round_rows(
    routed_items: list[dict[str, Any]],
    replay_items: list[dict[str, Any]],
    *,
    variant: str = "FULL",
    round_idx: int = 1,
) -> list[dict[str, Any]]:
    """Assemble single-decision Look2Box training rows with inverse-size weighting and variant gating.

    Variants:
      - OPSD: pure on-policy JSD on raw student box rollouts (ce=0, coord=0) + Anchor/Replay.
      - OPSD_VAC: adds VAC (vac_obs + vac_box) while keeping raw student box rollouts on GSC items.
      - OPSD_GSC: adds GSC (gsc_box + gsc_obs) with digit weights and expected-coordinate Smooth-L1.
      - FULL: full Look2Box combining OPSD, VAC, GSC, uniform Anchors, and unbiased SFT Replay.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unsupported Look2Box variant: {variant}")
    use_vac = variant in ("OPSD_VAC", "FULL")
    use_gsc = variant in ("OPSD_GSC", "FULL")

    counts = Counter(item["source_dataset"] for item in routed_items)
    median_n = statistics.median(counts.values()) if counts else 1.0

    rows: list[dict[str, Any]] = []
    for item in routed_items:
        role = item["role"]
        turn_kind = item["turn_kind"]
        ds = item["source_dataset"]
        w_ds = source_balance_weight(counts[ds], median_n)
        base_w = float(item.get("sample_weight", 1.0)) * w_ds

        if role == "vac" and not use_vac:
            continue

        if role == "gsc" and turn_kind == "gsc_box" and not use_gsc:
            # Pure on-policy OPSD evaluates JSD on the student's raw rollout without GT box leakage.
            raw_msgs = item.get("raw_student_messages") or item["messages"]
            teacher_msgs = build_decision_separated_teacher(
                "gsc",
                "gsc_box",
                raw_msgs,
                cue_text=item.get("cue_text"),
                target_type=item["target_type"],
                ref_box_str=item["ref_box_str"],
            )
            rows.append(
                {
                    "id": item["id"],
                    "source_id": item.get("source_id", item["id"]),
                    "source_dataset": ds,
                    "target_type": item["target_type"],
                    "role": "opsd_raw",
                    "turn_kind": "gsc_box",
                    "messages": raw_msgs,
                    "teacher_messages": teacher_msgs,
                    "images": list(item["images"]),
                    "tools": item.get("tools"),
                    "sample_weight": round(base_w, 4),
                    "ce_weight": 0.0,
                    "opsd_weight": ROLE_WEIGHTS["gsc_box"]["opsd"],
                    "coord_weight": 0.0,
                    "supervise_suffix_prefix": None,
                    "digit_place_weights": False,
                    "enable_coord_loss": False,
                    "round": round_idx,
                }
            )
            continue

        key = turn_kind if turn_kind in ROLE_WEIGHTS else f"{role}_box"
        rw = ROLE_WEIGHTS[key]
        teacher_msgs = build_decision_separated_teacher(
            role,
            turn_kind,
            item["messages"],
            cue_text=item.get("cue_text"),
            target_type=item.get("target_type"),
            ref_box_str=item.get("ref_box_str"),
            coarse_box=item.get("coarse_box"),
            recommended_tile=item.get("recommended_tile"),
        )
        rows.append(
            {
                "id": item["id"],
                "source_id": item.get("source_id", item["id"]),
                "source_dataset": ds,
                "target_type": item["target_type"],
                "role": role,
                "turn_kind": turn_kind,
                "messages": item["messages"],
                "teacher_messages": teacher_msgs,
                "images": list(item["images"]),
                "tools": item.get("tools"),
                "sample_weight": round(base_w, 4),
                "ce_weight": rw["ce"],
                "opsd_weight": rw["opsd"],
                "coord_weight": rw["coord"] if (use_gsc or role == "vac" or role == "anchor") else 0.0,
                "supervise_suffix_prefix": item.get("supervise_suffix_prefix") if (role == "gsc" and use_gsc) else None,
                "digit_place_weights": bool(role in ("gsc", "vac") and turn_kind.endswith("box")),
                "enable_coord_loss": bool(rw["coord"] > 0.0 and turn_kind.endswith("box")),
                "vac_grid_boost": 1.4 if turn_kind == "vac_obs" else 1.0,
                "vac_decision_boost": 1.1 if turn_kind == "vac_obs" else 1.0,
                "round": round_idx,
            }
        )

    for rep in replay_items:
        turn_kind = rep["turn_kind"]
        key = "replay_obs" if turn_kind.endswith("obs") else "replay_box"
        rw = ROLE_WEIGHTS[key]
        teacher_msgs = build_decision_separated_teacher(
            "replay",
            "anchor_obs" if key == "replay_obs" else "anchor_box",
            rep["messages"],
            cue_text=rep.get("cue_text"),
            target_type=rep.get("target_type"),
            ref_box_str=rep.get("ref_box_str"),
        )
        rows.append(
            {
                "id": rep["id"],
                "source_id": rep.get("source_id", rep["id"]),
                "source_dataset": rep["source_dataset"],
                "target_type": rep["target_type"],
                "role": "replay",
                "turn_kind": "anchor_obs" if key == "replay_obs" else "anchor_box",
                "messages": rep["messages"],
                "teacher_messages": teacher_msgs,
                "images": list(rep["images"]),
                "tools": rep.get("tools"),
                "sample_weight": float(rep.get("sample_weight", 1.0)),
                "ce_weight": rw["ce"],
                "opsd_weight": rw["opsd"],
                "coord_weight": rw["coord"],
                "supervise_suffix_prefix": None,
                "digit_place_weights": False,
                "enable_coord_loss": bool(rw["coord"] > 0.0),
                "round": round_idx,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)

    sp = sub.add_parser("split-stages", help="Create image-disjoint 70/30 D_SFT and D_L2B splits.")
    sp.add_argument("--input", type=Path, required=True)
    sp.add_argument("--output-dir", type=Path, required=True)
    sp.add_argument("--sft-ratio", type=float, default=0.70)
    sp.add_argument("--seed", type=int, default=SEED)

    pl = sub.add_parser("pool", help="Build sharded mining manifests on D_L2B.")
    pl.add_argument("--release", required=True)
    pl.add_argument("--available-images", required=True)
    pl.add_argument("--output", required=True)
    pl.add_argument("--shards", type=int, default=4)

    br = sub.add_parser("build-round", help="Assemble a routed single-decision Look2Box round JSONL.")
    br.add_argument("--routed", type=Path, required=True)
    br.add_argument("--replay", type=Path, required=True)
    br.add_argument("--output", type=Path, required=True)
    br.add_argument("--variant", choices=VARIANTS, default="FULL")
    br.add_argument("--round", dest="round_idx", type=int, choices=(1, 2), default=1)

    args = parser.parse_args()
    if args.stage == "split-stages":
        d_sft, d_l2b = split_stages(read_jsonl(args.input), sft_ratio=args.sft_ratio, seed=args.seed)
        write_jsonl(args.output_dir / "d_sft_70.jsonl", d_sft)
        write_jsonl(args.output_dir / "d_l2b_30.jsonl", d_l2b)
        print(json.dumps({"d_sft": len(d_sft), "d_l2b": len(d_l2b)}, ensure_ascii=False))
    elif args.stage == "pool":
        build_pool(args)
    else:
        rows = build_round_rows(
            read_jsonl(args.routed),
            read_jsonl(args.replay),
            variant=args.variant,
            round_idx=args.round_idx,
        )
        write_jsonl(args.output, rows)
        print(json.dumps({"rows": len(rows), "variant": args.variant, "round": args.round_idx}))


if __name__ == "__main__":
    main()
