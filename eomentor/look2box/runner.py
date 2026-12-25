"""Multi-GPU two-round Look2Box training and CPU LoRA merge launcher."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROUND_DEFAULTS = {
    1: {"lr": 3e-5, "vit_lr": 1e-5, "seed": 42},
    2: {"lr": 1.5e-5, "vit_lr": 5e-6, "seed": 42},
}


def build_train_command(args) -> tuple[list[str], dict[str, str]]:
    """Construct the ms-swift command and environment for one Look2Box training round."""
    gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()]
    n_gpus = len(gpu_list)
    if n_gpus < 1 or args.global_batch % n_gpus != 0:
        raise ValueError(f"global_batch ({args.global_batch}) must be divisible by GPU count ({n_gpus}).")
    ga = args.global_batch // n_gpus

    defaults = ROUND_DEFAULTS[args.round_idx]
    lr = args.lr if args.lr is not None else defaults["lr"]
    vit_lr = args.vit_lr if args.vit_lr is not None else defaults["vit_lr"]

    env = dict(
        os.environ,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES=args.gpus,
        PYTHONPATH=f"{ROOT}:{os.environ.get('PYTHONPATH', '')}".rstrip(":"),
        TOKENIZERS_PARALLELISM="false",
        QWENVL_BBOX_FORMAT="new",
        IMAGE_MAX_TOKEN_NUM="980",
        MAX_PIXELS="1003520",
        EOMENTOR_L2B_KL_DIR=args.kl_dir,
        EOMENTOR_L2B_ANCHOR_KL_DIR=args.anchor_kl_dir or args.kl_dir,
        EOMENTOR_L2B_HUBER_BETA=str(args.huber_beta),
        EOMENTOR_L2B_OBB_EDGE_WEIGHT=str(args.obb_edge_weight),
    )
    if n_gpus > 1:
        env["NPROC_PER_NODE"] = str(n_gpus)
        env["MASTER_PORT"] = str(args.master_port)
    else:
        env.pop("NPROC_PER_NODE", None)

    cmd = [
        "swift",
        "sft",
        "--model",
        str(args.parent),
        "--dataset",
        str(args.dataset),
        "--split_dataset_ratio",
        "0",
        "--dataset_shuffle",
        "true",
        "--train_dataloader_shuffle",
        "true",
        "--load_from_cache_file",
        "false",
        "--group_by_length",
        "false",
        "--seed",
        str(args.seed),
        "--data_seed",
        str(args.seed),
        "--num_train_epochs",
        str(args.epochs),
        "--add_non_thinking_prefix",
        "true",
        "--loss_scale",
        "default",
        "--disable_ignore_empty_think",
        "true",
        "--template",
        "eomentor_qwen3_5_look2box",
        "--external_plugins",
        str(ROOT / "eomentor/look2box/plugin.py"),
        "--preserve_thinking",
        "true",
        "--remove_unused_columns",
        "false",
        "--tuner_type",
        "lora",
        "--torch_dtype",
        "bfloat16",
        "--per_device_train_batch_size",
        "1",
        "--gradient_accumulation_steps",
        str(ga),
        "--learning_rate",
        str(lr),
        "--vit_lr",
        str(vit_lr),
        "--lora_rank",
        str(args.lora_rank),
        "--lora_alpha",
        str(args.lora_alpha),
        "--lora_dropout",
        "0.05",
        "--target_modules",
        "all-linear",
        "--freeze_vit",
        "false",
        "--freeze_aligner",
        "false",
        "--gradient_checkpointing",
        "true",
        "--vit_gradient_checkpointing",
        "true",
        "--attn_impl",
        "flash_attention_2",
        "--max_length",
        "4096",
        "--warmup_ratio",
        str(args.warmup_ratio),
        "--optim",
        "adamw_torch",
        "--lr_scheduler_type",
        "cosine",
        "--weight_decay",
        "0.1",
        "--adam_beta1",
        "0.9",
        "--adam_beta2",
        "0.95",
        "--adam_epsilon",
        "1e-8",
        "--max_grad_norm",
        "1.0",
        "--logging_steps",
        "5",
        "--logging_first_step",
        "true",
        "--eval_strategy",
        "no",
        "--save_strategy",
        "epoch",
        "--save_total_limit",
        "2",
        "--average_tokens_across_devices",
        "false",
        "--packing",
        "false",
        "--padding_free",
        "false",
        "--report_to",
        args.report_to,
        "--output_dir",
        str(args.output_dir),
        "--add_version",
        "false",
    ]
    if n_gpus > 1:
        cmd.extend(["--ddp_find_unused_parameters", "false"])
    return cmd, env


def build_merge_command(parent: Path, adapter_ckpt: Path, merged_dir: Path) -> list[str]:
    """Build CPU LoRA merge command for preparing the next round's parent or evaluation model."""
    return [
        "swift",
        "export",
        "--model",
        str(parent),
        "--adapters",
        str(adapter_ckpt),
        "--merge_lora",
        "true",
        "--device_map",
        "cpu",
        "--attn_impl",
        "sdpa",
        "--torch_dtype",
        "bfloat16",
        "--load_args",
        "false",
        "--output_dir",
        str(merged_dir),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", dest="round_idx", type=int, choices=(1, 2), default=1)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--global-batch", type=int, default=48)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--vit-lr", type=float, default=None)
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--kl-dir", choices=("jsd", "forward", "reverse"), default="jsd")
    parser.add_argument("--anchor-kl-dir", choices=("jsd", "forward", "reverse"), default=None)
    parser.add_argument("--huber-beta", type=float, default=0.02)
    parser.add_argument("--obb-edge-weight", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--master-port", type=int, default=29720)
    parser.add_argument("--report-to", default="none")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    cmd, env = build_train_command(args)
    if not args.execute:
        print(" ".join(shlex.quote(c) for c in cmd))
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, env=env, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
