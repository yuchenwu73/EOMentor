"""Unit tests for Look2Box routing, Pure-G4 VAC gates, and GSC geometry rules."""

import unittest

from eomentor.look2box.corrections import (
    ALTERNATIVE_GRIDS,
    action_text,
    action_transition,
    aligned_target,
    better_action,
    candidate_actions,
    check_vac_transition,
    coordinate_fields,
    correction_prefix,
    erroneous_field,
    gt_suffix_text,
    place_value_weights,
    route_rollout,
    source_balance_weight,
    visible_coverage,
)


class _CharTokenizer:
    """Deterministic single-character tokenizer for boundary and digit-weight tests."""

    def encode(self, text, add_special_tokens=False):
        return [ord(ch) for ch in text]

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        return "".join(chr(i) for i in ids)


class Look2BoxCoreTests(unittest.TestCase):
    def test_visible_coverage_and_source_balance_weight(self):
        # Half of a [0,0,100,100] HBB lies inside [0,0,50,100].
        cov = visible_coverage([0, 0, 100, 100], "hbb", (0, 0, 50, 100))
        self.assertAlmostEqual(cov, 0.5, places=6)
        self.assertAlmostEqual(source_balance_weight(1000, 1000), 1.0, places=6)
        self.assertEqual(source_balance_weight(100, 10000), 1.50)
        self.assertEqual(source_balance_weight(100000, 1000), 0.85)

    def test_three_way_diagnostic_routing(self):
        role, _ = route_rollout(0.45, 0.20, used_crop=True)
        self.assertEqual(role, "vac")
        role, _ = route_rollout(1.0, 0.20, used_crop=False, rel_long_edge=0.08)
        self.assertEqual(role, "vac")
        role, w_near = route_rollout(0.95, 0.62, used_crop=False)
        self.assertEqual(role, "gsc")
        self.assertEqual(w_near, 0.85)
        role, w_hard = route_rollout(0.95, 0.20, used_crop=False)
        self.assertEqual(role, "gsc")
        self.assertGreater(w_hard, w_near)
        role, _ = route_rollout(0.95, 0.82, used_crop=False)
        self.assertEqual(role, "anchor")

    def test_vac_transition_gates_and_pure_g4_candidates(self):
        self.assertEqual(ALTERNATIVE_GRIDS, ("G4",))
        self.assertTrue(
            check_vac_transition("crop_to_full", vis_cov=0.40, orig_iou=0.10, new_iou=0.72, new_vis_cov=1.0)
        )
        self.assertTrue(
            check_vac_transition("tile_to_tile", vis_cov=0.45, orig_iou=0.20, new_iou=0.75, new_vis_cov=0.95)
        )
        self.assertTrue(
            check_vac_transition("miss_rescue", vis_cov=0.20, orig_iou=0.0, new_iou=0.65, new_vis_cov=0.92)
        )
        self.assertTrue(
            check_vac_transition(
                "full_to_crop", vis_cov=1.0, orig_iou=0.20, new_iou=0.75, new_vis_cov=0.95, rel_long_edge=0.10
            )
        )
        # Large targets (rel_long_edge > 0.12) must not trigger full_to_crop.
        self.assertFalse(
            check_vac_transition(
                "full_to_crop", vis_cov=1.0, orig_iou=0.20, new_iou=0.80, new_vis_cov=1.0, rel_long_edge=0.25
            )
        )
        sample = {"target_type": "hbb", "gt_px": [480, 480, 520, 520], "image_size": [1000, 1000]}
        cands = candidate_actions(sample, None)
        self.assertIn(None, cands)
        g4_cands = [c for c in cands if c is not None]
        self.assertTrue(g4_cands and all(c.startswith("G4_") for c in g4_cands))
        self.assertEqual(action_transition("G4_R0_C0", None), "crop_to_full")
        self.assertIn("G4_R3_C3", action_text("G4_R3_C3"))

    def test_better_action_prefers_high_utility_minus_crop_cost(self):
        probes = [
            {"action": "G4_R0_C0", "iou": 0.20, "valid": True, "reachable": False},
            {"action": None, "iou": 0.85, "valid": True, "reachable": True},
            {"action": "G4_R3_C3", "iou": 0.855, "valid": True, "reachable": True},
        ]
        # No-crop utility 0.85 beats G4 utility 0.855 - 0.01 = 0.845.
        winner = better_action(probes, "G4_R0_C0", improvement=0.05, crop_cost=0.01)
        self.assertIsNotNone(winner)
        self.assertIsNone(winner["action"])

    def test_obb_vertex_alignment_prefix_and_place_weights(self):
        student = [100, 100, 300, 100, 300, 200, 100, 200]
        rotated_gt = [300, 100, 300, 200, 100, 200, 100, 100]
        self.assertEqual(aligned_target(student, rotated_gt, "obb"), student)

        bad_student = [100, 100, 300, 140, 300, 200, 100, 200]
        # Vertex 1's y differs -> first erroneous field snaps to vertex 1's x index (2).
        self.assertEqual(erroneous_field(bad_student, student, "obb", tolerance=2.0, relative=0.05), 2)

        tok = _CharTokenizer()
        text = "<think>\n\n</think>\n\n<answer><hbb>[100, 200, 714, 900]</hbb></answer>"
        ids = tok.encode(text)
        self.assertEqual(len(coordinate_fields(text, "hbb")), 4)
        pref = correction_prefix(tok, ids, 2, "hbb")
        self.assertEqual(tok.decode(pref), "<think>\n\n</think>\n\n<answer><hbb>[100, 200, ")
        suffix_ids = ids[len(pref) :]
        weights = place_value_weights(tok, pref, suffix_ids, "hbb")
        # For '714', digit weights are 1.5 (hundreds), 1.0 (tens), 0.5 (units).
        self.assertEqual(weights[:3], [1.5, 1.0, 0.5])
        self.assertTrue(gt_suffix_text(text, "hbb", 2, [100, 200, 720, 900]).startswith("720, 900"))


if __name__ == "__main__":
    unittest.main()
