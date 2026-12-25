import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from eomentor.grounding.geometry import tile_box


class LegacyEvaluatorTest(unittest.TestCase):
    def test_original_script_from_another_directory(self):
        checkout = Path(__file__).resolve().parents[1]
        script = checkout / "evaluation/evaluate_grounding.py"
        with tempfile.TemporaryDirectory() as directory:
            run = subprocess.run([sys.executable, str(script), "--help"], cwd=directory,
                                 check=True, text=True, capture_output=True)
            self.assertIn("--project-root", run.stdout)
        spec = importlib.util.spec_from_file_location("legacy_release_evaluator", script)
        legacy = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(legacy)
        self.assertIs(legacy.tile_box, tile_box)
        self.assertEqual(legacy.get_args(["--output-dir", "."]).project_root, checkout)

    def test_old_package_imports_resolve_to_the_native_operations(self):
        """Ensure the compatibility paths expose the same functions rather than duplicate implementations."""
        from eomentor.evaluation import backends, geometry, protocol
        from eomentor.grounding.backends import SwiftBackend
        from eomentor.grounding.protocol import parse_answer
        from eomentor.grounding.rollout import predict_sample

        self.assertIs(geometry.tile_box, tile_box)
        self.assertIs(backends.SwiftBackend, SwiftBackend)
        self.assertIs(protocol.parse_answer, parse_answer)
        self.assertIs(protocol.predict_sample, predict_sample)

    def test_report_appends_without_rewriting_legacy_entries(self):
        """Check the rendered summary and preserve pre-existing ledger entries when appending."""
        from eomentor.evaluation.reporting import append_ledger, render_markdown

        metrics = {"protocol": "adaptive", "split": "test", "complete": True,
                   "by_dataset": {"rsvg": {"n": 2, "acc@0.5": 0.5}}}
        manifest = {"status": "complete", "config": {}}
        report, wide = render_markdown(metrics, manifest)
        self.assertIn("## Benchmark summary", report)
        self.assertIn("50.00", report)
        with tempfile.TemporaryDirectory() as directory:
            ledger = Path(directory) / "ledger.md"
            old_entry = b"# EOMentor evaluation ledger\n\n## Previous run\n"
            ledger.write_bytes(old_entry)
            append_ledger(ledger, manifest, metrics, wide, Path(directory))
            self.assertTrue(ledger.read_bytes().startswith(old_entry))
            self.assertIn(wide[-1], ledger.read_text())
