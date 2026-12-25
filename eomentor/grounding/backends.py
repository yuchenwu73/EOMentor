"""Lazy Swift Transformers and vLLM adapters for the common generation protocol."""
from __future__ import annotations

import json
import os
import socket
from pathlib import Path
from typing import Any

from eomentor.serialization import strict_json

from .protocol import MAX_PIXELS

IMAGE_TOKENS = 980


VLLM_SETTINGS: dict[str, Any] = {"chunk_size": 64, "max_num_seqs": 64, "max_num_batched_tokens": 8192, "max_model_len": 4096,
                 "gpu_memory_utilization": 0.85, "attention_backend": "FLASH_ATTN", "batch_invariant": True,
                 "enable_prefix_caching": False}


INFERENCE_ENV = {"IMAGE_MAX_TOKEN_NUM": str(IMAGE_TOKENS), "IMAGE_MIN_TOKEN_NUM": "4",
                 "MAX_PIXELS": str(MAX_PIXELS), "MIN_PIXELS": "4096", "MAX_RATIO": "200",
                 "QWENVL_BBOX_FORMAT": "new", "TOKENIZERS_PARALLELISM": "false"}


def template_settings(template, enable_thinking=True, preserve_thinking=True, template_type="qwen3_5"):
    template.template_backend = "swift"
    template.enable_thinking = enable_thinking
    template.preserve_thinking = preserve_thinking
    template.max_length = 4096
    template.truncation_strategy = "raise"
    if template.template_meta.template_type != template_type:
        raise ValueError(f"Expected model template {template_type}")


def configure_engine_template(engine, args, backend):
    """Rebuild the native GeoBox-R1 chat template so role prefixes match its training format."""
    if args.prompt_style == "geobox":
        from swift.template import get_template

        engine.template = get_template(engine.processor, template_type="qwen3_vl",
            use_chat_template=True, enable_thinking=False, preserve_thinking=True,
            template_backend="swift", max_length=4096, truncation_strategy="raise")
        engine.template.set_mode("transformers" if backend == "hf" else "vllm")
        if engine.template.use_chat_template is not True:
            raise ValueError("GeoBox-R1 evaluation requires the complete chat template.")
    else:
        template_settings(engine.template, args.thinking_mode == "on",
                          getattr(args, "preserve_thinking", True), "qwen3_5")


def single_visible_gpu():
    mask = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not mask or len(mask.split(",")) != 1:
        raise ValueError("Set CUDA_VISIBLE_DEVICES to one GPU for inference.")
    return mask


def reply_record(choice, usage):
    calls = [{"name": c.function.name, "arguments": c.function.arguments}
             for c in choice.message.tool_calls or []]
    text = choice.message.content or ""
    if not isinstance(text, str) or usage.completion_tokens < 0:
        raise ValueError("The backend returned invalid text or token usage.")
    return {"text": text, "tool_calls": calls, "completion_tokens": usage.completion_tokens,
            "finish_reason": choice.finish_reason}


def _generate_greedy(engine, requests, max_tokens, seed):
    """Decode a batch with the same greedy settings and preserve the original text and tool calls."""
    from swift.infer_engine import InferRequest, RequestConfig

    inputs = [InferRequest(**request) for request in requests]
    config = RequestConfig(max_tokens=max_tokens, temperature=0.0, top_p=1.0, top_k=0,
                           repetition_penalty=1.0, seed=seed)
    replies = engine.infer(inputs, config, use_tqdm=False)
    records = []
    for reply in replies:
        if isinstance(reply, Exception):
            raise reply
        records.append(reply_record(reply.choices[0], reply.usage))
    return records


def _runtime_metadata(backend, engine, mask, prompt_style):
    import torch

    return {
        "backend": backend,
        "gpu": torch.cuda.get_device_name(0),
        "cuda_visible_devices": mask,
        "hostname": socket.gethostname(),
        "cuda_version": torch.version.cuda,
        "gpu_uuid": str(getattr(torch.cuda.get_device_properties(0), "uuid", "unknown")),
        "image_processor": json.loads(engine.processor.image_processor.to_json_string()),
        "template": engine.template.template_meta.template_type,
        "use_chat_template": engine.template.use_chat_template,
        "template_policy": "rebuild_explicit_qwen3_vl_chat_v1" if prompt_style == "geobox" else "existing_qwen3_5",
    }


class SwiftBackend:
    """Single-GPU Transformers backend for one request at a time."""
    def __init__(self, args):
        mask = single_visible_gpu()
        os.environ.update(INFERENCE_ENV)
        from importlib.metadata import version

        import torch
        from swift.infer_engine import TransformersEngine
        from transformers import set_seed

        if version("flash-attn").split("+")[0] != "2.8.3":
            raise ValueError("The Transformers backend requires flash-attn 2.8.3.")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable.")
        free, _ = torch.cuda.mem_get_info(0)
        if free < 14 * 1024**3:
            raise RuntimeError("The selected GPU has less than 14 GiB of available memory.")
        set_seed(args.seed)
        self.engine = TransformersEngine(str(args.model),
            adapters=[str(args.adapters)] if args.adapters else None,
            torch_dtype=torch.bfloat16, attn_impl="flash_attention_2", device_map={"": 0},
            max_batch_size=1, template_type="qwen3_vl" if args.prompt_style == "geobox" else "qwen3_5")
        configure_engine_template(self.engine, args, "hf")
        self.seed = args.seed
        self.runtime = _runtime_metadata("hf", self.engine, mask, args.prompt_style)
        self.runtime.update(
            flash_attn_version=version("flash-attn"),
            batch_size=1,
            timing_scope="per_sample_generation_and_crop_includes_first_sample_warmup_excludes_model_load",
        )

    def generate_many(self, requests, max_tokens):
        return _generate_greedy(self.engine, requests, max_tokens, self.seed)

    def generate(self, request, max_tokens):
        return self.generate_many([request], max_tokens)[0]


class VllmBackend:
    """Batch generation under the fixed vLLM scheduling and memory settings recorded for evaluation."""
    def __init__(self, args):
        mask = single_visible_gpu()
        os.environ.update(INFERENCE_ENV)

        os.environ["VLLM_BATCH_INVARIANT"] = "1" if VLLM_SETTINGS["batch_invariant"] else "0"
        from importlib.metadata import version

        import torch
        from swift.infer_engine import VllmEngine

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable.")
        free, total = torch.cuda.mem_get_info(0)
        if free < VLLM_SETTINGS["gpu_memory_utilization"] * total:
            raise RuntimeError("Available GPU memory is below the configured vLLM reservation.")
        lora_rank = None
        if args.adapters:
            lora_rank = strict_json((Path(args.adapters) / "adapter_config.json").read_text()).get("r")
            if type(lora_rank) is not int or lora_rank <= 0:
                raise ValueError("adapter_config.json must specify a positive LoRA rank.")
        settings = VLLM_SETTINGS
        self.engine = VllmEngine(str(args.model), adapters=[str(args.adapters)] if args.adapters else None,
            torch_dtype=torch.bfloat16, template_type="qwen3_vl" if args.prompt_style == "geobox" else "qwen3_5",
            gpu_memory_utilization=settings["gpu_memory_utilization"], max_model_len=settings["max_model_len"],
            max_num_seqs=settings["max_num_seqs"], limit_mm_per_prompt={"image": 2},
            enable_lora=bool(args.adapters), max_lora_rank=lora_rank or 16, seed=args.seed,
            enable_prefix_caching=settings["enable_prefix_caching"],
            engine_kwargs={"attention_backend": settings["attention_backend"],
                           "max_num_batched_tokens": settings["max_num_batched_tokens"]})
        configure_engine_template(self.engine, args, "vllm")
        self.seed = args.seed
        self.runtime = _runtime_metadata("vllm", self.engine, mask, args.prompt_style)
        self.runtime.update(
            vllm_version=version("vllm"),
            batch_size=settings["chunk_size"],
            vllm_settings=dict(settings),
            timing_scope="amortized_batched_generation_and_crop_per_sample_excludes_model_load",
        )

    def generate_many(self, requests, max_tokens):
        if not requests:
            return []
        # Keep the configured batch bound even when the caller submits its own list of requests.
        if len(requests) > VLLM_SETTINGS["chunk_size"]:
            raise ValueError("The request batch exceeds the configured chunk size.")
        return _generate_greedy(self.engine, requests, max_tokens, self.seed)


def make_backend(args):
    return VllmBackend(args) if args.backend == "vllm" else SwiftBackend(args)
