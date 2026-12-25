"""Fingerprint model files and verify the provenance of merged checkpoints."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .artifacts import file_sha, strict_json

MERGED_LINEAGE_KIND = "base_plus_lora_merged"


def checkpoint_signature(path, adapter=False, *, experiment_hint=None):
    """Fingerprint the actual model or adapter files, including all indexed weight shards."""
    path = Path(path).resolve()
    config = path / ("adapter_config.json" if adapter else "config.json")
    if not config.is_file():
        raise ValueError(f"Invalid {'adapter' if adapter else 'model'} directory: {path}")
    if adapter:
        weights = [p for p in (path / "adapter_model.safetensors", path / "adapter_model.bin") if p.is_file()]
    else:
        weights = sorted(path.glob("model*.safetensors")) or sorted(path.glob("pytorch_model*.bin"))
    if not weights:
        raise ValueError(f"No model weights found in {path}.")

    configs = sorted(p for p in path.iterdir() if p.is_file() and p.name != "model_lineage.json"
                     and (p.suffix == ".json" or p.name in {"chat_template.jinja", "tokenizer.model"}))
    result: dict[str, Any] = {"path": str(path), "files_sha256": {p.name: file_sha(p) for p in configs + weights}}
    if adapter and (path / "args.json").is_file():
        training = strict_json((path / "args.json").read_text())
        # Earlier exports stored the experiment in the directory above seed<N>.
        # Swift also supports named runs and direct <run>/checkpoint-<step> exports.
        seed_directory = next((p for p in path.parents if p.name == f"seed{training.get('seed')}"), None)
        if experiment_hint and experiment_hint in {p.name for p in path.parents}:
            experiment = experiment_hint
        elif seed_directory:
            experiment = seed_directory.parent.name
        else:
            experiment = training.get("run_name") or path.parent.name
        result["training_identity"] = {
            "experiment": experiment,
            "checkpoint": path.name, "seed": training.get("seed"),
            "num_train_epochs": training.get("num_train_epochs"),
            "lora_rank": training.get("lora_rank"), "lora_alpha": training.get("lora_alpha"),
            "dataset": training.get("dataset"), "val_dataset": training.get("val_dataset"),
        }

        for key, label in (("dataset", "train_records"), ("val_dataset", "val_records")):
            files = training.get(key)
            count = 0
            if isinstance(files, list) and files and all(isinstance(p, str) and Path(p).is_file() for p in files):
                for filename in files:
                    with Path(filename).open("rb") as handle:
                        count += sum(1 for line in handle if line.strip())
                result["training_identity"][label] = count
            else:
                result["training_identity"][label] = None
    return result


def model_lineage_signature(path, model):
    """Verify the base, adapter and merged weights against the claimed merge manifest."""
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(f"Model lineage file not found: {path}")
    lineage = strict_json(path.read_text(encoding="utf-8"))
    required = {
        "kind", "experiment", "seed", "training_identity",
        "base_model_path", "base_model_files_sha256",
        "source_adapter_path", "source_adapter_files_sha256",
        "merged_model_path", "merged_model_files_sha256",
    }
    if not isinstance(lineage, dict) or set(lineage) != required:
        raise ValueError(f"Expected exactly these model lineage fields: {sorted(required)}")
    if lineage["kind"] != MERGED_LINEAGE_KIND:
        raise ValueError(f"Expected lineage kind {MERGED_LINEAGE_KIND}.")
    if not isinstance(lineage["experiment"], str) or not lineage["experiment"].strip() or type(lineage["seed"]) is not int:
        raise ValueError("Model lineage requires a nonempty run name and integer seed.")
    training = lineage["training_identity"]
    if (not isinstance(training, dict) or training.get("experiment") != lineage["experiment"]
            or training.get("seed") != lineage["seed"]):
        raise ValueError("Training identity must match the declared experiment and seed.")

    def verified_signature(path_key, hashes_key, *, adapter=False):
        declared_path = lineage[path_key]
        declared_hashes = lineage[hashes_key]
        if not isinstance(declared_path, str) or not Path(declared_path).is_absolute():
            raise ValueError(f"Lineage path {path_key} must be absolute.")
        if (not isinstance(declared_hashes, dict) or not declared_hashes
                or any(not isinstance(name, str) or not name
                       or not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
                       for name, value in declared_hashes.items())):
            raise ValueError(f"Expected a nonempty map of filenames to lowercase SHA-256 values in {hashes_key}.")
        actual = checkpoint_signature(Path(declared_path), adapter=adapter, experiment_hint=lineage["experiment"])
        if actual["files_sha256"] != declared_hashes:
            raise ValueError(f"Recorded hashes in {hashes_key} differ from the local files.")
        return actual

    base = verified_signature("base_model_path", "base_model_files_sha256")
    adapter = verified_signature("source_adapter_path", "source_adapter_files_sha256", adapter=True)
    merged = verified_signature("merged_model_path", "merged_model_files_sha256")
    if Path(lineage["merged_model_path"]).resolve() != Path(model).resolve():
        raise ValueError("The merged_model_path in the lineage manifest must match --model.")
    if adapter.get("training_identity") != training:
        raise ValueError("Adapter training parameters differ from the declared lineage.")
    return {"path": str(path), "sha256": file_sha(path), "content": lineage}, merged, base
