"""Build immutable evaluation settings and comparable run identities."""
from __future__ import annotations

from eomentor.crops import CROP_MAX_SIDE, CROP_MIN_SIDE
from eomentor.grounding.backends import IMAGE_TOKENS, INFERENCE_ENV, VLLM_SETTINGS
from eomentor.grounding.protocol import (
    MAX_PIXELS,
    SYSTEM,
    SYSTEM_ZEROSHOT,
    ZOOM_TOOL,
    geobox_prompt,
)

from .artifacts import digest, implementation_digest
from .lineage import checkpoint_signature, model_lineage_signature

SCHEMA = "cueground-evaluation-v1"


def run_config(args, samples, sources):
    """Capture the model, sample contents, prompts and generation settings used to resume a run."""
    from importlib.metadata import PackageNotFoundError, version

    prompt_style = getattr(args, "prompt_style", "eomentor")
    if prompt_style not in {"eomentor", "zeroshot", "geobox"}:
        raise ValueError("Unknown prompt style.")
    lineage_path = getattr(args, "model_lineage", None)
    if lineage_path and args.adapters:
        raise ValueError("Choose either --model-lineage or --adapters.")
    if prompt_style in {"zeroshot", "geobox"} and (args.protocol != "full" or args.adapters or lineage_path):
        raise ValueError("Zero-shot and GeoBox prompts require full-image evaluation without adapters.")
    lineage = None
    model = checkpoint_signature(args.model)
    if lineage_path:
        lineage, verified_model, _ = model_lineage_signature(lineage_path, args.model)
        if model != verified_model:
            raise ValueError("Model files changed while verifying the lineage.")
    versions = {}
    packages = ("torch", "transformers", "ms-swift", "peft", "Pillow", "qwen-vl-utils",
                "vllm" if args.backend == "vllm" else "flash-attn")
    for name in packages:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "unavailable"
    backend_settings = dict(VLLM_SETTINGS) if args.backend == "vllm" else {"chunk_size": 1, "attn_impl": "flash_attention_2"}
    return {"schema": SCHEMA, "protocol": args.protocol, "split": args.split, "datasets": args.datasets,
            "limit_per_dataset": args.limit, "seed": args.seed, "max_tokens_per_turn": args.max_tokens,
            "temperature": 0.0, "max_tool_calls": 0 if prompt_style == "geobox" else 1, "max_length": 4096,
            "inference_backend": args.backend, "backend_settings": backend_settings,
            "inference_environment": INFERENCE_ENV,
            "image_max_tokens": IMAGE_TOKENS, "max_pixels": MAX_PIXELS,
            "crop_min_side": CROP_MIN_SIDE, "crop_max_side": CROP_MAX_SIDE, "bbox_format": "new",
            "source_rgb_cache_entries": 2,
            "enable_thinking": getattr(args, "thinking_mode", "on") == "on",
            "preserve_thinking": getattr(args, "preserve_thinking", True), "template_backend": "swift",
            **({"use_chat_template": True, "template_policy": "rebuild_explicit_qwen3_vl_chat_v1"}
               if prompt_style == "geobox" else {}),
            "dtype": "bfloat16", "versions": versions,
            "model": model,
            "adapters": checkpoint_signature(args.adapters, adapter=True) if args.adapters else None,
            "sources_sha256": sources, "selected_samples_sha256": digest(samples),
            "image_identity_policy": "sha256_per_unique_source_image",
            **({"model_lineage": lineage} if lineage else {}),
            **({"prompt_style": prompt_style} if prompt_style != "eomentor" else {}),
            **({"zoom_policy": {"threshold": args.zoom_threshold, "expansion": args.zoom_expansion},
                "refinement_context": args.refinement_context}
               if args.protocol == "coarse-to-fine" else {}),
            "prompt_sha256": digest([SYSTEM_ZEROSHOT, []]) if prompt_style == "zeroshot"
            else (digest([geobox_prompt("{query}", "hbb"), geobox_prompt("{query}", "obb"), []])
                  if prompt_style == "geobox" else digest([SYSTEM, ZOOM_TOOL])), "code_sha256": implementation_digest()}


def comparison_key(config, samples):
    """Remove machine-specific paths but retain sample contents and the evaluation protocol."""
    # The comparison key identifies the evaluation protocol; the separate run fingerprint includes model identity.
    excluded = {"model", "adapters", "model_lineage", "sources_sha256", "selected_samples_sha256", "coarse_reference"}
    protocol = {k: v for k, v in config.items() if k not in excluded}
    if config.get("coarse_reference"):
        protocol["coarse_reference_used"] = True
        protocol["coarse_code_sha256"] = config["coarse_reference"]["code_sha256"]
    lineage = (config.get("model_lineage") or {}).get("content") or {}
    protocol["base_model_files_sha256"] = (lineage.get("base_model_files_sha256")
                                               or config.get("model", {}).get("files_sha256"))
    identities = [{**{k: s[k] for k in ("id", "dataset", "target_type", "query", "image_size", "gt_px")},
                   "image_sha256": s["image_identity"]["sha256"]} for s in samples]
    return digest([protocol, identities])
