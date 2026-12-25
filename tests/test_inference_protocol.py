import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from eomentor.evaluation.lineage import checkpoint_signature, model_lineage_signature
from eomentor.grounding.geometry import map_to_full
from eomentor.grounding.protocol import build_request
from eomentor.grounding.rollout import predict_sample
from eomentor.inference import ground_image, load_model


class Replies:
    """A deterministic backend that also records the messages sent on each turn."""

    def __init__(self, *texts):
        self.texts = iter(texts)
        self.requests = []

    def generate_many(self, requests, max_tokens):
        self.requests.extend(requests)
        return [{"text": next(self.texts), "tool_calls": [], "completion_tokens": 3,
                 "finish_reason": "stop"} for _ in requests]


class GroundingProtocolTest(unittest.TestCase):
    """Use fixed replies to test crop-to-source mapping, invalid outputs and checkpoint provenance."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)
        self.image = self.directory / "sample.png"
        Image.new("RGB", (161, 101)).save(self.image)
        self.sample = {"id": "ex", "dataset": "user", "query": "the car", "target_type": "hbb",
                       "image_path": str(self.image), "image_size": [161, 101]}

    def test_load_model_reuses_the_grounding_protocol(self):
        adapter = self.directory / "adapter"
        adapter.mkdir()
        with patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "3"}):
            with patch("eomentor.inference.SwiftBackend") as backend:
                self.assertIs(load_model(self.directory, adapter), backend.return_value)
                options = backend.call_args.args[0]
                self.assertEqual(options.model, self.directory)
                self.assertEqual(options.adapters, adapter)
                self.assertEqual(options.prompt_style, "eomentor")
                self.assertTrue(options.preserve_thinking)
        with self.assertRaises(FileNotFoundError):
            load_model(self.directory, self.directory / "missing")

    def test_full_image_horizontal_box(self):
        replies = Replies("<answer><hbb>[0,0,1000,1000]</hbb></answer>")
        result = predict_sample(self.sample, replies, self.directory, "full")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(replies.requests[0]["tools"], [])
        self.assertEqual(result["answer_coordinate_frame"], "full_norm1000")
        self.assertEqual(map_to_full(result["prediction_norm1000"], "hbb", [161, 101]),
                         [0., 0., 161., 101.])

    def test_adaptive_crop_oriented_box(self):
        self.sample["target_type"] = "obb"
        replies = Replies('<tool_call>{"name":"crop_zoom","arguments":{"region_id":"G4_R2_C6"}}</tool_call>',
                          "<answer><obb>[0,0,1000,0,1000,1000,0,1000]</obb></answer>")
        result = predict_sample(self.sample, replies, self.directory, "adaptive")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["crop"]["box_px"], [120, 25, 161, 51])
        self.assertEqual(result["answer_coordinate_frame"], "crop_norm1000")
        self.assertEqual(len(replies.requests[-1]["images"]), 2)
        self.assertEqual(map_to_full(result["prediction_norm1000"], "obb", [161, 101],
                                        result["crop"]["box_px"]),
                         [120., 25., 161., 25., 161., 51., 120., 51.])

    def test_tool_rejected_without_crop(self):
        call = '<tool_call>{"name":"crop_zoom","arguments":{"region_id":"G4_R2_C6"}}</tool_call>'
        result = predict_sample(self.sample, Replies(call), self.directory, "full")
        self.assertEqual(result["status"], "invalid_tool")
        self.assertIsNone(result["crop"])

    def test_protocol_text_and_tool_schema(self):
        direct = build_request(self.sample, "full")
        adaptive = build_request(self.sample, "adaptive")
        self.assertEqual(direct["messages"], adaptive["messages"])
        self.assertEqual(direct["messages"][-1]["content"], "<image>\nQuery: the car\nOutput type: hbb\nMode: route")
        self.assertEqual(adaptive["tools"][0]["function"]["name"], "crop_zoom")

    def test_single_image_api_returns_source_pixels(self):
        replies = Replies("<answer><hbb>[0,0,1000,1000]</hbb></answer>")
        self.assertEqual(ground_image(replies, self.image, "the car", protocol="full"), {
            "status": "ok", "type": "hbb", "image_size": [161, 101],
            "box_pixels": [0., 0., 161., 101.], "crop_window_pixels": None,
        })

    def test_invalid_answer_has_no_box(self):
        result = ground_image(Replies("no target"), self.image, "the car")
        self.assertEqual(result["status"], "invalid_answer")
        self.assertIsNone(result["box_pixels"])

    def test_model_lineage_supports_named_and_legacy_adapter_exports(self):
        for run, seed, legacy in [("new-run", 19, False), ("direct", 42, True)]:
            with self.subTest(run=run, seed=seed):
                parent = self.directory / run
                base, merged = parent / "base", parent / "merged"
                adapter = parent / f"seed{seed}" / "v0" / "checkpoint-10" if legacy else parent / "checkpoint-10"
                for path in (base, merged):
                    path.mkdir(parents=True)
                    (path / "config.json").write_text("{}")
                    (path / "model.safetensors").write_bytes(b"test data")
                adapter.mkdir(parents=True)
                (adapter / "adapter_config.json").write_text("{}")
                (adapter / "adapter_model.safetensors").write_bytes(b"test adapter")
                (adapter / "args.json").write_text(json.dumps({"seed": seed}))
                identity = checkpoint_signature(adapter, adapter=True)["training_identity"]
                self.assertEqual(identity["experiment"], run)
                data = {"kind": "base_plus_lora_merged", "experiment": run, "seed": seed, "training_identity": identity}
                for role, path in (("base_model", base), ("source_adapter", adapter), ("merged_model", merged)):
                    data[role + "_path"] = str(path)
                    data[role + "_files_sha256"] = checkpoint_signature(path, adapter=role == "source_adapter")["files_sha256"]
                manifest = parent / "lineage.json"
                manifest.write_text(json.dumps(data))
                model_lineage_signature(manifest, merged)
                (adapter / "adapter_model.safetensors").write_bytes(b"modified")
                with self.assertRaisesRegex(ValueError, "hashes"):
                    model_lineage_signature(manifest, merged)
