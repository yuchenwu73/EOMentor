"""Exercise the documented data workflow with a deterministic local vision endpoint."""

import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from eomentor.earthcues import export
from eomentor.look2box import dataset
from eomentor.sft.prepare import choose_window, normalize_trajectory


class DataWorkflowTest(unittest.TestCase):
    def test_training_contract(self):
        record = {
            "dataset": "rsvg",
            "image_size": [800, 800],
            "bbox": [210, 220, 250, 260],
            "poly": [[210, 220], [250, 220], [250, 260], [210, 260]],
            "question": "the pale building",
            "image_path": "rsvg/test.png",
            "sample_id": "rsvg:1",
        }
        route = {
            "anchor": "appearance",
            "steps": [
                {
                    "scope": "object",
                    "cue": "appearance",
                    "action": "emit",
                    "evidence": "a pale rectangular roof",
                }
            ],
        }
        row = export.build_row(record, route, "route")
        row["sft_id"] = "rsvg:1::route::appearance"
        ready = normalize_trajectory(export.training_payload(row))
        ready["images"] = [record["image_path"]]
        self.assertEqual(choose_window(record["image_size"], record["bbox"]), "G4_R1_C1")
        digest = hashlib.sha256(json.dumps(ready, sort_keys=True).encode()).hexdigest()
        self.assertEqual(digest, "fbbfa3a7b01f442e841d67da2c563c6c50bd659d14421b38b394a047847fc6f7")

    def test_training_pipeline(self):
        response = {"index": 0, "pass": True, "reason": "visible"}
        payloads = [
            {
                "routes": [
                    {
                        "anchor": "appearance",
                        "steps": [
                            {
                                "scope": "object",
                                "cue": "appearance",
                                "action": "emit",
                                "evidence": "a pale rectangular roof",
                            }
                        ],
                    }
                ],
                "inapplicable": [
                    {"cue": c, "reason": "ambiguous"} for c in ("location", "scale_shape", "relation")
                ],
            },
            {"verdicts": [response], "inapplicable_verdicts": [dict(response, index=i) for i in range(3)]},
            {"point": [500, 500], "reason": "inside roof"},
        ]

        class Teacher(BaseHTTPRequestHandler):
            def send_json(self, value):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(value).encode())

            def do_GET(self):
                self.send_json({"data": [{"id": "fixture", "max_model_len": 8192}]})

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_json({"choices": [{"message": {"content": json.dumps(payloads.pop(0))}}]})

            def log_message(self, *args):
                pass

        with TemporaryDirectory() as name, HTTPServer(("127.0.0.1", 0), Teacher) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            work = Path(name)
            assets = work / "data/earthcues_assets"
            ann = assets / "annotations"
            ann.mkdir(parents=True)
            images = assets / "images/rsvg"
            images.mkdir(parents=True)
            Image.new("RGB", (80, 80), "gray").save(images / "roof.png")
            row = {
                "dataset": "rsvg",
                "question_id": 1,
                "image_id": "roof.png",
                "question": "the gray roof",
                "bbox": [20, 20, 60, 60],
            }
            (ann / "rsvg_train.jsonl").write_text((json.dumps(row) + "\n") * 2)
            env = {
                **os.environ,
                "EARTHCUES_ASSETS": str(assets),
                "EARTHCUES_ROOT": name,
                "NO_PROXY": "127.0.0.1",
                "no_proxy": "127.0.0.1",
            }

            def run(module, *args):
                cmd = [sys.executable, "-m", "eomentor." + module, *map(str, args)]
                result = subprocess.run(
                    cmd, capture_output=True, text=True, env=env, timeout=30, check=False
                )
                self.assertEqual(result.returncode, 0, result.stderr + result.stdout)

            try:
                run("earthcues.filter_sources", "--datasets", "rsvg")
                self.assertEqual(len((ann / "clean/rsvg_train.clean.jsonl").read_text().splitlines()), 1)
                shared = [
                    "--datasets",
                    "rsvg",
                    "--api",
                    f"http://127.0.0.1:{server.server_port}/v1",
                    "--model",
                    "fixture",
                    "--workers",
                    "1",
                ]
                run("earthcues.propose", *shared)
                run("earthcues.verify", *shared)
                run(
                    "earthcues.export",
                    "--datasets",
                    "rsvg",
                    "--zoom",
                    "--require-cot",
                    "--direct-ratio",
                    "0",
                    "--look2box-release",
                    "--val-frac",
                    "0",
                    "--out-prefix",
                    "earthcues",
                    "--output-dir",
                    work / "routes",
                )
                run("sft.prepare", "--source-dir", work / "routes", "--output-dir", work / "sft")
                teacher_record = json.loads((work / "outputs/earthcues/verified_rsvg.jsonl").read_text())
                release = work / "routes"
                candidate = json.loads((release / "full/train.jsonl").read_text())
                self.assertEqual(
                    candidate,
                    {
                        "id": teacher_record["sample_id"],
                        "split": "train",
                        "original_verified_record": teacher_record,
                    },
                )
                available = work / "images.txt"
                available.write_text("rsvg/roof.png\n")
                with patch.object(dataset, "ROOT", work):
                    dataset.build_pool(
                        SimpleNamespace(
                            release=release, available_images=available, output=work / "pool", shards=1
                        )
                    )
                sample = json.loads((work / "pool/shard0.jsonl").read_text())
                self.assertEqual(sample["id"], candidate["id"])
                self.assertEqual(sample["gt_px"], row["bbox"])
                run(
                    "earthcues.export",
                    "--datasets",
                    "rsvg",
                    "--direct-ratio",
                    "0",
                    "--require-cot",
                    "--look2box-release",
                    "--val-frac",
                    "0.999999",
                    "--output-dir",
                    work / "val-routes",
                )
                self.assertTrue((work / "val-routes/earthcues_val.jsonl").read_text().strip())
                self.assertEqual((work / "val-routes/full/train.jsonl").read_text(), "")
                self.assertEqual(payloads, [])
                ready = json.loads((work / "sft/train.jsonl").read_text())
                self.assertEqual(len(ready["images"]), 1)
                self.assertTrue(ready["id"].endswith("::route::direct_full"))
                self.assertTrue(ready["messages"][-1]["content"].startswith("<think>\n\n</think>"))
            finally:
                server.shutdown()
                thread.join()
