"""Dataset paths, record identities, input validation and run manifests."""

import hashlib
import json
import os


ROOT = os.path.abspath(os.environ.get("EARTHCUES_ROOT", "."))

ASSETS = os.path.abspath(
    os.environ.get("EARTHCUES_ASSETS", os.path.join(ROOT, "data/earthcues_assets"))
)

CLEAN = os.path.join(ASSETS, "annotations/clean")

IMG_ROOT = os.path.join(ASSETS, "images")

OUT_DIR = os.path.join(ROOT, "outputs/earthcues")

DATASETS = ["rsvg", "dior_rsvg", "opt_rsvg", "xlrs", "geochat", "vrsbench", "avvg"]

OBB_SETS = {"geochat", "vrsbench", "avvg"}


def load_prompt(name):
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts", name)
    with open(p, encoding="utf-8") as f:
        t = f.read()
    return t, hashlib.sha256(t.encode()).hexdigest()[:16]


def config_fingerprint(config):
    payload = json.dumps(
        config, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:20]


def file_sha256(path):
    return file_sha256_full(path)[:20]


# Bind the filtered annotations to this proposal run using the full file digest.
def file_sha256_full(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def shared_code_hashes():
    """Fingerprint the data, cue and rendering rules used by a construction run."""
    directory = os.path.dirname(__file__)
    files = {
        "records": __file__,
        "routes": os.path.join(directory, "routes.py"),
        "views": os.path.join(directory, "views.py"),
        "crops": os.path.join(directory, "..", "crops.py"),
    }
    return {name: file_sha256(path) for name, path in files.items()}


# Check the filtering manifest before using its provenance in a run fingerprint.
def clean_source_provenance(dataset):
    clean_path = os.path.join(CLEAN, f"{dataset}_train.clean.jsonl")
    manifest_path = os.path.join(CLEAN, "filter_manifest.json")
    try:
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read clean-data manifest: {manifest_path}") from exc
    if manifest.get("schema_version") != "cueref-clean-manifest-v2":
        raise ValueError("Unexpected clean-data manifest schema")
    entry = (manifest.get("datasets") or {}).get(dataset)
    if not isinstance(entry, dict):
        raise ValueError(f"Dataset missing from clean-data manifest: {dataset}")
    expected_sha = entry.get("clean_sha256")
    if (
        not isinstance(expected_sha, str)
        or file_sha256_full(clean_path) != expected_sha
    ):
        raise ValueError(f"Clean file checksum mismatch: {clean_path}")
    kept = (entry.get("stats") or {}).get("kept")
    if not isinstance(kept, int) or kept <= 0:
        raise ValueError(f"Invalid clean-data record count: {dataset}")
    return {
        "schema_version": manifest["schema_version"],
        "filter_script_sha256": manifest.get("filter_script_sha256"),
        "clean_sha256": expected_sha,
        "records": kept,
    }


def load_run_manifest(path):
    try:
        with open(path, encoding="utf-8") as f:
            manifest = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read run manifest: {path}") from exc
    if not isinstance(manifest, dict) or not isinstance(
        manifest.get("run_fingerprint"), str
    ):
        raise ValueError(f"Invalid run manifest: {path}")
    return manifest


# Only append to an existing output if its data and construction settings match this run.
def ensure_run_manifest(path, config, guarded_paths=()):
    fingerprint = config_fingerprint(config)
    expected = {
        "schema_version": "cueref-run-manifest-v1",
        "run_fingerprint": fingerprint,
        "config": config,
    }
    if os.path.exists(path):
        current = load_run_manifest(path)
        if current != expected:
            raise ValueError(
                f"Run configuration differs from {path}. Choose a fresh output directory."
            )
        return fingerprint
    nonempty = [
        p for p in guarded_paths if os.path.exists(p) and os.path.getsize(p) > 0
    ]
    if nonempty:
        raise ValueError(f"Found outputs without their run manifest: {nonempty[:3]}")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(expected, f, ensure_ascii=False, indent=2, sort_keys=True)
    os.replace(tmp, path)
    return fingerprint


def done_ids(path):
    ids = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    sample_id = json.loads(line)["sample_id"]
                except (json.JSONDecodeError, KeyError, TypeError) as exc:
                    raise ValueError(
                        f"{path}:{lineno} malformed record or missing sample_id"
                    ) from exc
                if not isinstance(sample_id, str) or not sample_id:
                    raise ValueError(f"{path}:{lineno} invalid sample_id")
                ids.add(sample_id)
    return ids


# Source question IDs can repeat, so derive the record ID from the example content.
def make_sample_id(dataset, rec):
    identity = {
        "dataset": dataset,
        "image_path": rec.get("image_path"),
        "question_id": rec.get("question_id"),
        "question": rec.get("question"),
        "bbox": rec.get("bbox"),
        "poly": rec.get("poly"),
    }
    return f"{dataset}:{config_fingerprint(identity)}"


# Split on the source image so its queries stay together.
def image_group_id(rec):
    payload = f"{rec.get('dataset')}|{rec.get('image_path')}".encode()
    return hashlib.sha256(payload).hexdigest()[:20]


# Attach stable record IDs and skip completed entries when resuming a source.
def load_clean(ds, limit=0, skip=frozenset(), pilot_seed=None):
    if pilot_seed is not None and not limit:
        raise ValueError("pilot_seed_requires_limit")
    all_recs = []
    with open(
        os.path.join(CLEAN, f"{ds}_train.clean.jsonl"), encoding="utf-8"
    ) as stream:
        for line in stream:
            r = json.loads(line)
            r.setdefault("source_question_id", r.get("question_id"))
            r["sample_id"] = make_sample_id(ds, r)
            all_recs.append(r)
    if pilot_seed is not None:
        groups = {}
        for rec in all_recs:
            groups.setdefault(image_group_id(rec), []).append(rec)

        def stable_rank(value):
            return hashlib.sha256(f"{pilot_seed}|{value}".encode()).hexdigest()

        selected = []
        for group_id in sorted(groups, key=stable_rank):
            selected.append(
                min(groups[group_id], key=lambda r: stable_rank(r["sample_id"]))
            )
            if len(selected) >= limit:
                break
        return [rec for rec in selected if rec["sample_id"] not in skip]

    recs = [rec for rec in all_recs if rec["sample_id"] not in skip]
    return recs[:limit] if limit else recs
