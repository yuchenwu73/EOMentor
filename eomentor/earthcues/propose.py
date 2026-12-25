# Generate candidate cue routes offline using a marked view of the referred target.


import argparse
from contextlib import closing
import json
import os
import threading


from .records import (
    DATASETS,
    OBB_SETS,
    OUT_DIR,
    clean_source_provenance,
    done_ids,
    ensure_run_manifest,
    file_sha256,
    load_clean,
    load_prompt,
    shared_code_hashes,
)
from .routes import CUES_ALL, NEAR_SQUARE, ROUTE_SCHEMA_VERSION, cue_whitelist, validate_steps
from .views import draw_target as draw_target, render_proposal_views, render_views as render_views
from .teacher import (
    bounded_thread_map,
    call_teacher,
    check_teacher_health,
    parse_json_obj,
    teacher_runtime_contract,
)

MAX_INAPPLICABLE_REASON_CHARS = 200
SEMANTIC_REPAIR_ATTEMPTS = 1
SEMANTIC_REPAIR_POLICY = "validator_feedback_regenerate_v1"
MIN_XLRS_TEACHER_CONTEXT = 8192
# These descriptions are part of the teacher input. Keep their wording aligned across language editions.
CUE_DEFINITIONS = {
    "appearance": "visual attributes of the target itself (category, colour/tone, texture, material)",
    "location": "absolute position in the image frame (e.g. upper-right area, along the lower edge)",
    "scale_shape": "qualitative footprint or proportion (e.g. the smallest of three, a long thin one)",
    "relation": "position relative to another clearly visible object; the reference must be findable",
    "axis_orientation": (
        "the undirected principal image axis (diagonal/horizontal/vertical), modulo "
        "180 degrees; never heading, front, bow, or compass north"
    ),
}


# Show the teacher only the cue categories permitted for this box type.
def render_cue_definitions(whitelist):

    return "\n".join(f'- "{cue}": {CUE_DEFINITIONS[cue]}.' for cue in whitelist)


# Every eligible category must occur exactly once, either in a route or in the inapplicable list.
def validate_bundle(obj, whitelist):

    if not isinstance(obj, dict):
        return None, None, "bad_bundle_type"
    routes = obj.get("routes")
    if not isinstance(routes, list) or not routes:
        return None, None, "no_routes"
    kept, seen = [], set()
    for r in routes:
        if not isinstance(r, dict):
            return None, None, "bad_route_type"
        anchor = r.get("anchor")
        if anchor not in whitelist:
            return None, None, f"illegal_anchor:{anchor}"
        if anchor in seen:
            return None, None, f"duplicate_anchor:{anchor}"
        err = validate_steps(r.get("steps"), whitelist, anchor=anchor)
        if err:
            return None, None, f"route:{anchor}:{err}"
        seen.add(anchor)
        kept.append({"anchor": anchor, "steps": r["steps"]})

    raw_inap = obj.get("inapplicable")
    if not isinstance(raw_inap, list):
        return None, None, "bad_inapplicable_type"
    inap = []
    inap_seen = set()
    for it in raw_inap:
        if not isinstance(it, dict):
            return None, None, "bad_inapplicable_item"
        cue, reason = it.get("cue"), it.get("reason")
        if cue not in whitelist:
            return None, None, f"illegal_inapplicable:{cue}"
        if cue in seen or cue in inap_seen:
            return None, None, f"duplicate_partition:{cue}"
        if not isinstance(reason, str) or not 0 < len(reason.strip()) <= MAX_INAPPLICABLE_REASON_CHARS:
            return None, None, f"bad_inapplicable_reason:{cue}"
        inap_seen.add(cue)
        inap.append({"cue": cue, "reason": reason.strip()})

    covered = seen | inap_seen
    if covered != set(whitelist):
        missing = sorted(set(whitelist) - covered)
        return None, None, "incomplete_perspective_partition:" + ",".join(missing)
    return kept, inap, None


# Give the teacher one complete regeneration attempt using the original validation errors.
def semantic_repair_prompt(prompt, error):

    return (
        prompt
        + "\n\n# Deterministic validator feedback\n"
        + f"Your previous JSON was rejected with code: {error[:160]}\n"
        + "Regenerate the ENTIRE JSON object from scratch. Before returning, verify that every "
        "allowed perspective appears exactly once across routes and inapplicable; each route's "
        "final cue equals its anchor; and no cue repeats within a route. Do not explain the repair."
    )


# Retry semantic failures with the error code and keep malformed responses in the retry queue.
def request_valid_bundle(call_once, prompt, whitelist, max_repairs=SEMANTIC_REPAIR_ATTEMPTS):

    errors = []
    raw = ""
    for attempt in range(max_repairs + 1):
        current_prompt = prompt if attempt == 0 else semantic_repair_prompt(prompt, errors[-1])
        raw = call_once(current_prompt)
        try:
            parsed = parse_json_obj(raw, "routes")
        except Exception as exc:
            return (
                None,
                None,
                raw,
                f"malformed_teacher_output:{type(exc).__name__}:{exc}",
                attempt + 1,
                errors,
            )
        routes, inapplicable, error = validate_bundle(parsed, whitelist)
        if error is None:
            return routes, inapplicable, raw, None, attempt + 1, errors
        errors.append(error)
    return routes, inapplicable, raw, errors[-1], max_repairs + 1, errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:8027/v1")
    ap.add_argument("--model", default="qwen3.8-27b")
    ap.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    ap.add_argument(
        "--limit", type=int, default=0, help="Maximum number of records per dataset for a pilot"
    )
    ap.add_argument("--pilot-seed", help="With --limit, sample one record per image using a stable hash")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument(
        "--temperature", type=float, default=0.3, help="Proposal sampling temperature (API seed 0)"
    )
    ap.add_argument(
        "--include-rejects", action="store_true", help="Retry rejected records, skipping successful IDs"
    )
    ap.add_argument("--thinking", action="store_true", help="Enable teacher thinking mode")
    ap.add_argument(
        "--output-dir", default=OUT_DIR, help="Proposal output directory, unique per configuration"
    )
    ap.add_argument("--max-consecutive-retries", type=int, default=8)
    args = ap.parse_args()

    try:
        teacher_contract = teacher_runtime_contract(check_teacher_health(args.api), args.model)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
    if "xlrs" in args.datasets and teacher_contract["max_model_len"] < MIN_XLRS_TEACHER_CONTEXT:
        raise SystemExit(
            f"XLRS multi-view input requires max_model_len >= {MIN_XLRS_TEACHER_CONTEXT}, "
            f"got {teacher_contract['max_model_len']}"
        )

    os.makedirs(args.output_dir, exist_ok=True)
    prompt_tpl, prompt_sha = load_prompt("gen_cue_route.txt")
    lock = threading.Lock()

    for ds in args.datasets:
        out_p = os.path.join(args.output_dir, f"route_{ds}.jsonl")
        rej_p = os.path.join(args.output_dir, f"route_{ds}.reject.jsonl")
        retry_p = os.path.join(args.output_dir, f"route_{ds}.retry.jsonl")
        run_config = {
            "stage": "propose_v2",
            "schema_version": ROUTE_SCHEMA_VERSION,
            "dataset": ds,
            "model": args.model,
            "prompt_sha": prompt_sha,
            "temperature": args.temperature,
            "thinking": args.thinking,
            "teacher_runtime": teacher_contract,
            "semantic_repair_attempts": SEMANTIC_REPAIR_ATTEMPTS,
            "semantic_repair_policy": SEMANTIC_REPAIR_POLICY,
            "pilot_seed": args.pilot_seed,
            "pilot_limit": args.limit if args.pilot_seed is not None else None,
            "selection_policy": (
                "stable_image_group_hash_v1" if args.pilot_seed is not None else "source_order_remaining_v1"
            ),
            "clean_source": clean_source_provenance(ds),
            "cue_whitelist": CUES_ALL,
            "near_square": NEAR_SQUARE,
            "view_policy": "adaptive_g16_full_budget_tile_grayscale_locator_v11",
            "code_sha": {
                "generator": file_sha256(__file__),
                **shared_code_hashes(),
                "teacher_client": file_sha256(os.path.join(os.path.dirname(__file__), "teacher.py")),
            },
        }
        try:
            run_fingerprint = ensure_run_manifest(
                os.path.join(args.output_dir, f"route_{ds}.run.json"),
                run_config,
                guarded_paths=(out_p, rej_p, retry_p),
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        if args.include_rejects and os.path.exists(rej_p):
            os.replace(rej_p, rej_p + ".bak")
        skip = done_ids(out_p) if args.include_rejects else done_ids(out_p) | done_ids(rej_p)
        try:
            recs = load_clean(ds, args.limit, skip, pilot_seed=args.pilot_seed)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        print(f"[{ds}] todo={len(recs)} skipped={len(skip)}", flush=True)
        with (
            open(out_p, "a", encoding="utf-8") as fo,
            open(rej_p, "a", encoding="utf-8") as fr,
            open(retry_p, "a", encoding="utf-8") as ft,
        ):

            def work(r, _ds=ds, _fo=fo, _fr=fr, _ft=ft, _run_fingerprint=run_fingerprint):
                is_obb = _ds in OBB_SETS
                wl = cue_whitelist(r, is_obb)
                raw = ""
                view_meta = None
                proposal_attempts = 0
                semantic_repair_errors = []
                try:
                    imgs, note, view_meta = render_proposal_views(r)
                    prompt = (
                        prompt_tpl.replace("<<VIEW_NOTE>>", note)
                        .replace("<<MARKER>>", "quadrilateral outline" if is_obb else "rectangle")
                        .replace("<<QUESTION>>", r["question"])
                        .replace("<<CUE_WHITELIST>>", json.dumps(wl))
                        .replace("<<CUE_DEFINITIONS>>", render_cue_definitions(wl))
                    )

                    def call_once(current_prompt):
                        return call_teacher(
                            args.api,
                            args.model,
                            current_prompt,
                            imgs,
                            args.temperature,
                            thinking=args.thinking,
                        )

                    routes, inap, raw, err, proposal_attempts, semantic_repair_errors = (
                        request_valid_bundle(call_once, prompt, wl)
                    )
                except Exception as e:
                    routes, inap = None, None
                    err = f"infrastructure:{type(e).__name__}:{e}"
                    status = "retry"
                else:
                    status = (
                        "retry"
                        if err and err.startswith("malformed_teacher_output:")
                        else "reject"
                        if err
                        else "ok"
                    )
                row = {
                    **r,
                    "schema_version": ROUTE_SCHEMA_VERSION,
                    "routes": routes,
                    "inapplicable": inap,
                    "cue_whitelist": wl,
                    "target_type": "obb" if is_obb else "hbb",
                    "proposal_view": view_meta,
                    "proposal_attempts": proposal_attempts,
                    "semantic_repair_errors": semantic_repair_errors,
                    "training_eligible": False,
                    "teacher_raw": (raw[-1500:] if raw else None) if err else None,
                    "route_error": err,
                    "provenance": {
                        "model": args.model,
                        "prompt_sha": prompt_sha,
                        "temperature": args.temperature,
                        "thinking": args.thinking,
                        "run_fingerprint": _run_fingerprint,
                        "stage": "propose_v2" if status == "ok" else f"propose_{status}_v2",
                    },
                }
                with lock:
                    target = {"ok": _fo, "reject": _fr, "retry": _ft}[status]
                    target.write(json.dumps(row, ensure_ascii=False) + "\n")
                    target.flush()
                return status, len(routes or [])

            stats = {"ok": 0, "reject": 0, "retry": 0, "routes": 0}
            retry_streak = 0
            with closing(bounded_thread_map(work, recs, args.workers)) as results:
                for i, (status, n) in enumerate(results):
                    stats[status] += 1
                    retry_streak = retry_streak + 1 if status == "retry" else 0
                    if retry_streak >= args.max_consecutive_retries:
                        raise SystemExit(
                            f"[{ds}] {retry_streak} consecutive retries; check teacher service and output"
                        )
                    stats["routes"] += n
                    if (i + 1) % 200 == 0:
                        print(
                            f"[{ds}] {i + 1}/{len(recs)} ok={stats['ok']} reject={stats['reject']} "
                            f"retry={stats['retry']} "
                            f"routes={stats['routes']} ({stats['routes'] / max(stats['ok'], 1):.2f}/record)",
                            flush=True,
                        )
        print(f"[{ds}] done {stats}", flush=True)


if __name__ == "__main__":
    main()
