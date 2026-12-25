# Use separate prompts to check semantics and to relocate the target from the route alone.


import argparse
from contextlib import closing
import json
import os
import threading

from .records import (
    DATASETS,
    OUT_DIR,
    done_ids,
    ensure_run_manifest,
    file_sha256,
    load_prompt,
    load_run_manifest,
    shared_code_hashes,
)
from .routes import MIN_RELOCATION_IOU, ROUTE_SCHEMA_VERSION, VERIFIED_STAGE
from .views import render_verification_views, tile_norm_point_to_full
from .teacher import (
    bounded_thread_map,
    call_teacher,
    check_teacher_health,
    parse_json_obj,
    teacher_runtime_contract,
)


# Number the evidence steps without revealing the route's category to the teacher.
def render_candidates(routes):

    lines = []
    for i, r in enumerate(routes):
        chain = " -> ".join(s["evidence"].strip().rstrip(".") for s in r["steps"])
        lines.append(f"[{i}] {chain}")
    return "\n".join(lines)


def render_inapplicable(items):
    if not items:
        return "(none)"
    return "\n".join(f"[{i}] cue={item['cue']}; reason={item['reason']}" for i, item in enumerate(items))


def norm_hbb(rec):
    width, height = rec["image_size"]
    x1, y1, x2, y2 = rec["bbox"]
    return [
        round(x1 / width * 1000),
        round(y1 / height * 1000),
        round(x2 / width * 1000),
        round(y2 / height * 1000),
    ]


def hbb_iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-9)


def valid_norm_hbb(box):
    return (
        isinstance(box, list)
        and len(box) == 4
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in box)
        and all(0 <= v <= 1000 for v in box)
        and box[0] < box[2]
        and box[1] < box[3]
    )


def valid_norm_point(point):
    return (
        isinstance(point, list)
        and len(point) == 2
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in point)
        and all(0 <= v <= 1000 for v in point)
    )


# Treat boundary points as inside the ordered convex quadrilateral.
def point_in_polygon(point, polygon, eps=1e-6):

    x, y = point
    crosses = []
    for i, (x1, y1) in enumerate(polygon):
        x2, y2 = polygon[(i + 1) % len(polygon)]
        crosses.append((x2 - x1) * (y - y1) - (y2 - y1) * (x - x1))
    return not (any(v > eps for v in crosses) and any(v < -eps for v in crosses))


# The point-in-polygon test checks target identity without requiring the teacher to estimate box size.
def apply_point_relocation(route, obj, rec):

    point, reason = obj.get("point"), obj.get("reason")
    if not isinstance(reason, str) or not 0 < len(reason.strip()) <= 120:
        raise ValueError("bad_relocation_reason")
    if point is not None and not valid_norm_point(point):
        raise ValueError("bad_relocation_point")
    if point is None:
        hit = False
    else:
        W, H = rec["image_size"]
        pixel_point = [point[0] / 1000 * W, point[1] / 1000 * H]
        hit = point_in_polygon(pixel_point, rec["poly"])
    final_reason = reason.strip() if hit or point is None else "relocation point outside GT polygon"
    return {
        **route,
        "verified": hit,
        "verify_reason": final_reason,
        "relocation_metric": "point_in_gt_polygon",
        "relocation_hit": hit,
        "pred_point_norm1000": point,
        "relocation_iou": None,
        "pred_hbb_norm1000": None,
    }


# Attach semantic decisions to their route IDs before running each relocation probe separately.
def apply_verdicts(routes, obj):

    verdicts = obj.get("verdicts")
    if not isinstance(verdicts, list) or len(verdicts) != len(routes):
        raise ValueError("no_verdicts")
    by_idx = {}
    for v in verdicts:
        if not isinstance(v, dict) or not isinstance(v.get("index"), int):
            raise ValueError("bad_verdict_schema")
        idx, passed, reason = v["index"], v.get("pass"), v.get("reason")
        if idx in by_idx:
            raise ValueError("duplicate_verdict_index")
        if not isinstance(passed, bool):
            raise ValueError("non_boolean_verdict")
        if not isinstance(reason, str) or not 0 < len(reason.strip()) <= 120:
            raise ValueError("bad_verdict_reason")
        by_idx[idx] = (passed, reason.strip())
    if set(by_idx) != set(range(len(routes))):
        raise ValueError("incomplete_verdict_indices")
    out = []
    for i, r in enumerate(routes):
        semantic_ok, reason = by_idx[i]
        out.append({**r, "semantic_verified": semantic_ok, "semantic_verify_reason": reason})
    return [r for r in out if r["semantic_verified"]], out


def apply_relocation(route, obj, gt_bbox, min_iou=MIN_RELOCATION_IOU):
    box, reason = obj.get("bbox"), obj.get("reason")
    if not isinstance(reason, str) or not 0 < len(reason.strip()) <= 120:
        raise ValueError("bad_relocation_reason")
    if box is not None and not valid_norm_hbb(box):
        raise ValueError("bad_relocation_bbox")
    iou = hbb_iou(box, gt_bbox) if box is not None else 0.0
    verified = box is not None and iou >= min_iou
    final_reason = (
        reason.strip()
        if verified
        else (f"relocation IoU {iou:.3f} below {min_iou:.2f}" if box is not None else reason.strip())
    )
    return {
        **route,
        "verified": verified,
        "verify_reason": final_reason,
        "pred_hbb_norm1000": box,
        "relocation_iou": iou,
    }


def apply_inapplicable_verdicts(items, obj):
    if not items and "inapplicable_verdicts" not in obj:
        return [], []
    verdicts = obj.get("inapplicable_verdicts")
    if not isinstance(verdicts, list) or len(verdicts) != len(items):
        raise ValueError("bad_inapplicable_verdict_count")
    by_idx = {}
    for verdict in verdicts:
        if not isinstance(verdict, dict) or not isinstance(verdict.get("index"), int):
            raise ValueError("bad_inapplicable_verdict_schema")
        idx, passed, reason = verdict["index"], verdict.get("pass"), verdict.get("reason")
        if idx in by_idx:
            raise ValueError("duplicate_inapplicable_index")
        if not isinstance(passed, bool):
            raise ValueError("non_boolean_inapplicable_verdict")
        if not isinstance(reason, str) or not 0 < len(reason.strip()) <= 120:
            raise ValueError("bad_inapplicable_verdict_reason")
        by_idx[idx] = (passed, reason.strip())
    if set(by_idx) != set(range(len(items))):
        raise ValueError("incomplete_inapplicable_indices")
    out = [
        {**item, "verified": by_idx[i][0], "verify_reason": by_idx[i][1]} for i, item in enumerate(items)
    ]
    return [item for item in out if item["verified"]], out


# An example is eligible only if at least one route passes both checks.
def final_verification_error(passed_routes):

    return None if passed_routes else "all_routes_failed_verification"


def main():
    """Use the same proposal manifest when resuming so that route IDs and image views still refer to the same inputs."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:8027/v1")
    ap.add_argument("--model", default="qwen3.8-27b")
    ap.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument(
        "--temperature", type=float, default=0.0, help="Verification sampling temperature (default: 0)"
    )
    ap.add_argument("--include-rejects", action="store_true")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--input-dir", default=OUT_DIR, help="Input directory with proposal records")
    ap.add_argument(
        "--output-dir", default=OUT_DIR, help="Output directory for this verification configuration"
    )
    ap.add_argument("--max-consecutive-retries", type=int, default=8)
    args = ap.parse_args()

    try:
        teacher_contract = teacher_runtime_contract(check_teacher_health(args.api), args.model)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
    if "xlrs" in args.datasets and teacher_contract["max_model_len"] < 8192:
        raise SystemExit(
            f"XLRS multi-view input requires max_model_len >= 8192, got {teacher_contract['max_model_len']}"
        )

    prompt_tpl, prompt_sha = load_prompt("verify_cue_route.txt")
    relocate_tpl, relocate_sha = load_prompt("relocate_cue_route.txt")
    os.makedirs(args.output_dir, exist_ok=True)
    lock = threading.Lock()

    for ds in args.datasets:
        src = os.path.join(args.input_dir, f"route_{ds}.jsonl")
        if not os.path.exists(src):
            raise SystemExit(f"[{ds}] Missing {src}. Run python -m eomentor.earthcues.propose first.")
        try:
            source_manifest = load_run_manifest(os.path.join(args.input_dir, f"route_{ds}.run.json"))
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        source_fingerprint = source_manifest["run_fingerprint"]
        out_p = os.path.join(args.output_dir, f"verified_{ds}.jsonl")
        rej_p = os.path.join(args.output_dir, f"verified_{ds}.reject.jsonl")
        retry_p = os.path.join(args.output_dir, f"verified_{ds}.retry.jsonl")
        run_config = {
            "stage": VERIFIED_STAGE,
            "schema_version": ROUTE_SCHEMA_VERSION,
            "dataset": ds,
            "model": args.model,
            "verify_prompt_sha": prompt_sha,
            "relocate_prompt_sha": relocate_sha,
            "temperature": args.temperature,
            "thinking": args.thinking,
            "teacher_runtime": teacher_contract,
            "relocation_metric": "point_in_gt_polygon_v1",
            "view_policy": "student_aligned_1003520px_clean_full_fixed_tile_relocation_v5",
            "source_run_fingerprint": source_fingerprint,
            "code_sha": {
                "verifier": file_sha256(__file__),
                **shared_code_hashes(),
                "teacher_client": file_sha256(os.path.join(os.path.dirname(__file__), "teacher.py")),

            },
        }
        try:
            run_fingerprint = ensure_run_manifest(
                os.path.join(args.output_dir, f"verified_{ds}.run.json"),
                run_config,
                guarded_paths=(out_p, rej_p, retry_p),
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        if args.include_rejects and os.path.exists(rej_p):
            os.replace(rej_p, rej_p + ".bak")
        skip = done_ids(out_p) if args.include_rejects else done_ids(out_p) | done_ids(rej_p)

        recs = []
        with open(src, encoding="utf-8") as source_file:
            for lineno, line in enumerate(source_file, 1):
                r = json.loads(line)
                if (
                    r.get("schema_version") != ROUTE_SCHEMA_VERSION
                    or r.get("provenance", {}).get("stage") != "propose_v2"
                    or r.get("provenance", {}).get("run_fingerprint") != source_fingerprint
                    or not r.get("routes")
                ):
                    raise SystemExit(f"{src}:{lineno} proposal run fingerprint mismatch")
                if r["sample_id"] not in skip:
                    recs.append(r)
                if args.limit and len(recs) >= args.limit:
                    break
        print(f"[{ds}] todo={len(recs)} skipped={len(skip)}", flush=True)
        with (
            open(out_p, "a", encoding="utf-8") as fo,
            open(rej_p, "a", encoding="utf-8") as fr,
            open(retry_p, "a", encoding="utf-8") as ft,
        ):

            def work(
                r,
                _source_fingerprint=source_fingerprint,
                _run_fingerprint=run_fingerprint,
                _fo=fo,
                _fr=fr,
                _ft=ft,
            ):
                raw = ""
                relocation_raw = []
                try:
                    imgs, note, relocation_frame = render_verification_views(r)
                    prompt = (
                        prompt_tpl.replace("<<VIEW_NOTE>>", note)
                        .replace("<<QUESTION>>", r["question"])
                        .replace("<<CANDIDATES>>", render_candidates(r["routes"]))
                        .replace("<<INAPPLICABLE>>", render_inapplicable(r.get("inapplicable") or []))
                    )
                    raw = call_teacher(
                        args.api, args.model, prompt, imgs, args.temperature, thinking=args.thinking
                    )
                except Exception as e:
                    passed, all_v, inap_passed, inap_all = None, None, None, None
                    err = f"infrastructure:{type(e).__name__}:{e}"
                    status = "retry"
                else:
                    try:
                        verdict_obj = parse_json_obj(raw, "verdicts")
                        semantic_passed, semantic_all = apply_verdicts(r["routes"], verdict_obj)
                        inap_passed, inap_all = apply_inapplicable_verdicts(
                            r.get("inapplicable") or [], verdict_obj
                        )
                        relocated_by_anchor = {}
                        for route in semantic_passed:
                            if relocation_frame is None:
                                frame_instruction = "Report one point in norm1000 coordinates relative to the CLEAN full image."
                            else:
                                frame_instruction = (
                                    "Use the SECOND image (the fixed zoom tile) and report one point in "
                                    "norm1000 coordinates relative to that tile, not the full image."
                                )
                            relocation_prompt = (
                                relocate_tpl.replace("<<VIEW_NOTE>>", note)
                                .replace("<<FRAME_INSTRUCTION>>", frame_instruction)
                                .replace("<<CANDIDATE>>", render_candidates([route]))
                            )
                            relocate_raw = call_teacher(
                                args.api,
                                args.model,
                                relocation_prompt,
                                imgs,
                                args.temperature,
                                thinking=False,
                                max_tokens=256,
                            )
                            relocation_raw.append(relocate_raw)
                            relocate_obj = parse_json_obj(relocate_raw, "point")
                            raw_point = relocate_obj.get("point")
                            if relocation_frame is None:
                                full_point = raw_point
                            else:
                                full_point = tile_norm_point_to_full(
                                    raw_point, relocation_frame["crop_box"], r["image_size"]
                                )
                            relocated = apply_point_relocation(
                                route, {**relocate_obj, "point": full_point}, r
                            )
                            relocated["relocation_frame"] = (
                                "full_norm1000" if relocation_frame is None else "fixed_tile_norm1000"
                            )
                            if relocation_frame is not None:
                                relocated["relocation_region_id"] = relocation_frame["region_id"]
                                relocated["pred_tile_point_norm1000"] = raw_point
                            relocated_by_anchor[route["anchor"]] = relocated
                        all_v = []
                        for route in semantic_all:
                            if route["semantic_verified"]:
                                all_v.append(relocated_by_anchor[route["anchor"]])
                            else:
                                all_v.append(
                                    {
                                        **route,
                                        "verified": False,
                                        "verify_reason": route["semantic_verify_reason"],
                                        "pred_hbb_norm1000": None,
                                        "relocation_iou": None,
                                    }
                                )
                        passed = [route for route in all_v if route["verified"]]
                    except Exception as e:
                        passed, all_v, inap_passed, inap_all = None, None, None, None
                        err = f"malformed_teacher_output:{type(e).__name__}:{e}"
                        status = "retry"
                    else:
                        err = final_verification_error(passed)
                        status = "reject" if err else "ok"
                row = {
                    **r,
                    "schema_version": ROUTE_SCHEMA_VERSION,
                    "routes": passed if not err else r.get("routes"),
                    "routes_all": all_v,
                    "inapplicable": inap_passed if not err else r.get("inapplicable"),
                    "inapplicable_all": inap_all,
                    "verify_error": err,
                    "training_eligible": not bool(err),
                    "teacher_raw_verify": (raw[-1500:] if raw else None) if err else None,
                    "teacher_raw_relocate": (
                        [text[-800:] for text in relocation_raw] if err and relocation_raw else None
                    ),
                }
                row["provenance"] = {
                    **r.get("provenance", {}),
                    "verify_prompt_sha": prompt_sha,
                    "relocate_prompt_sha": relocate_sha,
                    "verify_model": args.model,
                    "verify_temperature": args.temperature,
                    "relocation_calls": len(relocation_raw),
                    "source_run_fingerprint": _source_fingerprint,
                    "run_fingerprint": _run_fingerprint,
                    "stage": VERIFIED_STAGE if status == "ok" else f"verify_{status}_v2",
                }
                with lock:
                    target = {"ok": _fo, "reject": _fr, "retry": _ft}[status]
                    target.write(json.dumps(row, ensure_ascii=False) + "\n")
                    target.flush()
                return status, len(passed or []), len(all_v or [])

            st = {"ok": 0, "reject": 0, "retry": 0, "kept": 0, "total": 0}
            retry_streak = 0
            with closing(bounded_thread_map(work, recs, args.workers)) as results:
                for i, (status, k, t) in enumerate(results):
                    st[status] += 1
                    retry_streak = retry_streak + 1 if status == "retry" else 0
                    if retry_streak >= args.max_consecutive_retries:
                        raise SystemExit(
                            f"[{ds}] {retry_streak} consecutive retries; check teacher service and output"
                        )
                    st["kept"] += k
                    st["total"] += t
                    if (i + 1) % 200 == 0:
                        rate = st["kept"] / max(st["total"], 1)
                        print(
                            f"[{ds}] {i + 1}/{len(recs)} ok={st['ok']} reject={st['reject']} "
                            f"retry={st['retry']} "
                            f"route pass rate={rate:.1%}",
                            flush=True,
                        )
        print(f"[{ds}] done {st} route pass rate={st['kept'] / max(st['total'], 1):.1%}", flush=True)


if __name__ == "__main__":
    main()
