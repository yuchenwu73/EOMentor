"""Unit tests for decision-separated text-block privileged teacher conditioning."""

import unittest

from eomentor.look2box.teacher import (
    build_decision_separated_teacher,
    extract_cue_text,
    format_box_teacher_guidance,
    format_vac_obs_teacher_guidance,
)


class TeacherConditioningTests(unittest.TestCase):
    def setUp(self):
        self.student_messages = [
            {"role": "system", "content": "You are a remote sensing grounding model."},
            {"role": "user", "content": "<image>\nQuery: the white plane\nOutput type: hbb\nMode: route"},
            {"role": "assistant", "content": "<think>\n\n</think>\n\n<answer><hbb>[100, 200, 300, 400]</hbb></answer>"},
        ]

    def test_turn2_box_teacher_appends_cues_and_reference_box_without_mutating_student(self):
        teacher = build_decision_separated_teacher(
            "gsc",
            "gsc_box",
            self.student_messages,
            cue_text="Upper-left tarmac -> White aircraft next to hangar",
            target_type="hbb",
            ref_box_str="<hbb>[100, 200, 300, 400]</hbb>",
        )
        self.assertIsNotNone(teacher)
        self.assertEqual(teacher[-1], self.student_messages[-1])
        self.assertIn("[Privileged teacher guidance", teacher[1]["content"])
        self.assertIn("Reference HBB in final view: <answer><hbb>[100, 200, 300, 400]</hbb></answer>.", teacher[1]["content"])
        self.assertNotIn("Privileged teacher guidance", self.student_messages[1]["content"])

    def test_turn1_vac_obs_adds_coarse_region_and_tile(self):
        teacher = build_decision_separated_teacher(
            "vac",
            "vac_obs",
            self.student_messages,
            cue_text="Eastmost football field",
            coarse_box=[691, 411, 757, 467],
            recommended_tile="G4_R3_C5",
        )
        self.assertIsNotNone(teacher)
        self.assertIn("Coarse target region in full image: [691, 411, 757, 467].", teacher[1]["content"])
        self.assertIn("Recommended crop_zoom tile: G4_R3_C5.", teacher[1]["content"])

    def test_turn1_preservation_rows_stay_unprivileged(self):
        self.assertIsNone(build_decision_separated_teacher("anchor", "anchor_obs", self.student_messages))
        self.assertIsNone(build_decision_separated_teacher("gsc", "gsc_obs", self.student_messages))

    def test_extract_cue_text_and_guidance_helpers(self):
        rec = {"routes": [{"steps": [{"evidence": "Row of planes"}, {"evidence": "Second from left"}]}]}
        self.assertEqual(extract_cue_text(rec), "Row of planes -> Second from left")
        self.assertIn("Reference OBB", format_box_teacher_guidance("cue", "obb", "<obb>[0,0,1,0,1,1,0,1]</obb>"))
        self.assertIn("answer directly", format_vac_obs_teacher_guidance("cue", None, None))


if __name__ == "__main__":
    unittest.main()
