"""Unit tests for 70/30 image-disjoint splitting, routed round datasets, and runner commands."""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

from eomentor.look2box.dataset import ROLE_WEIGHTS, build_round_rows, split_stages
from eomentor.look2box.runner import build_train_command

ROOT = Path(__file__).resolve().parents[1]


class Look2BoxDatasetAndRunnerTests(unittest.TestCase):
    def test_image_disjoint_70_30_split(self):
        records = []
        for ds in ("rsvg", "geochat"):
            for img_idx in range(20):
                for q_idx in range(2):
                    records.append(
                        {"id": f"{ds}:{img_idx}:{q_idx}", "dataset": ds, "image_path": f"{ds}/img_{img_idx}.jpg"}
                    )
        d_sft, d_l2b = split_stages(records, sft_ratio=0.70, seed=42)
        self.assertEqual(len(d_sft) + len(d_l2b), len(records))
        sft_imgs = {r["image_path"] for r in d_sft}
        l2b_imgs = {r["image_path"] for r in d_l2b}
        self.assertEqual(sft_imgs & l2b_imgs, set())
        self.assertEqual(len(sft_imgs), 28)
        self.assertEqual(len(l2b_imgs), 12)

    def test_build_round_rows_across_ablation_variants(self):
        base_user = {"role": "user", "content": "<image>\nQuery: plane\nOutput type: hbb\nMode: route"}
        routed = [
            {
                "id": "s1::vac_obs",
                "source_dataset": "rsvg",
                "target_type": "hbb",
                "role": "vac",
                "turn_kind": "vac_obs",
                "messages": [base_user, {"role": "assistant", "content": "<think>\n\n</think>\n\n<tool_call>..."}],
                "images": ["rsvg/a.jpg"],
                "cue_text": "plane on left",
                "coarse_box": [10, 20, 30, 40],
                "recommended_tile": "G4_R1_C1",
            },
            {
                "id": "s2::gsc_box",
                "source_dataset": "geochat",
                "target_type": "hbb",
                "role": "gsc",
                "turn_kind": "gsc_box",
                "messages": [base_user, {"role": "assistant", "content": "<think>\n\n</think>\n\n<answer><hbb>[10, 20, 30, 40]</hbb></answer>"}],
                "raw_student_messages": [base_user, {"role": "assistant", "content": "<think>\n\n</think>\n\n<answer><hbb>[50, 60, 70, 80]</hbb></answer>"}],
                "images": ["geochat/b.jpg"],
                "cue_text": "harbor",
                "ref_box_str": "<hbb>[10, 20, 30, 40]</hbb>",
            },
        ]
        replay = [
            {
                "id": "r1::obs",
                "source_dataset": "rsvg",
                "target_type": "hbb",
                "turn_kind": "anchor_obs",
                "messages": [base_user, {"role": "assistant", "content": "<think>\n\n</think>\n\n<tool_call>..."}],
                "images": ["rsvg/c.jpg"],
            }
        ]

        full_rows = build_round_rows(routed, replay, variant="FULL", round_idx=1)
        self.assertEqual(len(full_rows), 3)
        self.assertEqual(full_rows[0]["opsd_weight"], ROLE_WEIGHTS["vac_obs"]["opsd"])
        self.assertIsNotNone(full_rows[0]["teacher_messages"])
        self.assertIsNone(full_rows[2]["teacher_messages"])

        opsd_rows = build_round_rows(routed, replay, variant="OPSD", round_idx=1)
        self.assertEqual(len(opsd_rows), 2)
        raw_box = next(r for r in opsd_rows if r["id"] == "s2::gsc_box")
        self.assertEqual(raw_box["ce_weight"], 0.0)
        self.assertEqual(raw_box["coord_weight"], 0.0)
        self.assertIn("[50, 60, 70, 80]", raw_box["messages"][-1]["content"])

    def test_runner_round1_round2_hyperparameters_and_shell_dry_run(self):
        base = dict(
            parent=Path("models/sft"),
            dataset=Path("data/round1.jsonl"),
            output_dir=Path("outputs/round1"),
            gpus="0,1,2,3",
            global_batch=48,
            epochs=1.0,
            lr=None,
            vit_lr=None,
            lora_rank=64,
            lora_alpha=128,
            warmup_ratio=0.06,
            kl_dir="jsd",
            anchor_kl_dir=None,
            huber_beta=0.02,
            obb_edge_weight=0.0,
            seed=42,
            master_port=29720,
            report_to="none",
        )
        cmd1, env1 = build_train_command(SimpleNamespace(round_idx=1, **base))
        cmd2, _ = build_train_command(SimpleNamespace(round_idx=2, **base))
        self.assertEqual(env1["NPROC_PER_NODE"], "4")
        self.assertEqual(env1["EOMENTOR_L2B_KL_DIR"], "jsd")
        self.assertEqual(env1["EOMENTOR_L2B_HUBER_BETA"], "0.02")
        self.assertEqual(cmd1[cmd1.index("--gradient_accumulation_steps") + 1], "12")
        self.assertEqual(cmd1[cmd1.index("--lora_rank") + 1], "64")
        self.assertEqual(cmd1[cmd1.index("--lora_alpha") + 1], "128")
        self.assertEqual(cmd1[cmd1.index("--freeze_vit") + 1], "false")
        self.assertEqual(cmd1[cmd1.index("--freeze_aligner") + 1], "false")
        self.assertEqual(cmd1[cmd1.index("--learning_rate") + 1], "3e-05")
        self.assertEqual(cmd2[cmd2.index("--learning_rate") + 1], "1.5e-05")
        self.assertEqual(cmd2[cmd2.index("--vit_lr") + 1], "5e-06")

        env = dict(
            os.environ,
            PYTHON=sys.executable,
            MODEL="models/sft",
            DATA_FILE="data/round1.jsonl",
            OUTPUT_DIR="outputs/round1",
            ROUND="1",
        )
        out = subprocess.check_output(
            ["bash", str(ROOT / "scripts/train_look2box.sh"), "--dry-run"],
            cwd=ROOT,
            env=env,
            text=True,
        )
        self.assertIn("eomentor_qwen3_5_look2box", out)
        self.assertIn("--lora_rank 64", out)


if __name__ == "__main__":
    unittest.main()
