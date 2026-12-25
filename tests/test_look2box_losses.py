"""Unit tests for per-decision CE, symmetric JSD OPSD, and differentiable box geometry."""

import unittest

import torch

from eomentor.look2box.losses import (
    DIGIT_TOKEN_IDS,
    apply_vac_obs_boost,
    expected_coord_smooth_l1,
    extract_box_digit_structure,
    sequence_divergence,
    weighted_sequence_ce,
)


class _DigitAwareTokenizer:
    """Minimal tokenizer mapping '0'..'9' to Qwen3.5 digit token IDs (15..24)."""

    def encode(self, text, add_special_tokens=False):
        out = []
        for ch in text:
            if "0" <= ch <= "9":
                out.append(15 + (ord(ch) - ord("0")))
            else:
                out.append(100 + ord(ch))
        return out

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        chars = []
        for tid in ids:
            if 15 <= tid <= 24:
                chars.append(chr(ord("0") + (tid - 15)))
            else:
                chars.append(chr(tid - 100))
        return "".join(chars)


class Look2BoxLossTests(unittest.TestCase):
    def test_jsd_symmetry_and_zero_at_equality(self):
        s = torch.randn(6, 32, requires_grad=True)
        t = torch.randn(6, 32)
        mask = torch.tensor([True, True, True, True, False, False])

        jsd_st = sequence_divergence(s, t, mask, mode="jsd")
        jsd_ts = sequence_divergence(t, s.detach(), mask, mode="jsd")
        self.assertAlmostEqual(float(jsd_st.item()), float(jsd_ts.item()), places=5)
        self.assertGreater(float(jsd_st.item()), 0.0)
        jsd_st.backward()
        self.assertIsNotNone(s.grad)
        self.assertTrue(torch.isfinite(s.grad).all())

        same = sequence_divergence(t, t, mask, mode="jsd")
        self.assertAlmostEqual(float(same.item()), 0.0, places=6)

        fwd = sequence_divergence(s.detach(), t, mask, mode="forward")
        rev = sequence_divergence(s.detach(), t, mask, mode="reverse")
        self.assertGreater(float(fwd.item()), 0.0)
        self.assertGreater(float(rev.item()), 0.0)

    def test_weighted_sequence_ce_ignores_masked_tokens(self):
        logits = torch.zeros(4, 10, requires_grad=True)
        targets = torch.tensor([1, 2, -100, 3])
        scales = torch.tensor([2.0, 1.0, 0.0, 0.0])
        loss = weighted_sequence_ce(logits, targets, scales)
        # Uniform logits over 10 classes -> NLL = log(10).
        self.assertAlmostEqual(float(loss.item()), float(torch.log(torch.tensor(10.0))), places=5)
        loss.backward()
        self.assertTrue(torch.allclose(logits.grad[2], torch.zeros(10)))
        self.assertTrue(torch.allclose(logits.grad[3], torch.zeros(10)))

    def test_expected_coord_smooth_l1_hbb_and_obb_cyclic_invariance(self):
        tok = _DigitAwareTokenizer()
        text = "<answer><obb>[100, 200, 300, 200, 300, 400, 100, 400]</obb></answer>"
        ids = tok.encode(text)
        scales = [1.0] * len(ids)
        infos = extract_box_digit_structure(ids, scales, tok, "obb", apply_place_weights=True)
        self.assertEqual(len(infos), 8)

        # Build sharp logits predicting the exact 1-step cyclically shifted OBB.
        shifted_text = "<answer><obb>[300, 200, 300, 400, 100, 400, 100, 200]</obb></answer>"
        shifted_ids = tok.encode(shifted_text)
        logits = torch.full((len(ids), 30), -30.0, requires_grad=True)
        with torch.no_grad():
            for pos, tid in enumerate(shifted_ids):
                if 15 <= tid <= 24:
                    logits[pos, tid] = 30.0

        c_idx, d_pos, d_mul = [], [], []
        targets = [c["target_val"] for c in infos]
        for ci, c in enumerate(infos):
            for k_pos, mul in c["digits"]:
                c_idx.append(ci)
                d_pos.append(k_pos)
                d_mul.append(mul)

        loss = expected_coord_smooth_l1(
            logits,
            torch.tensor(targets, dtype=torch.float32),
            torch.tensor(c_idx, dtype=torch.long),
            torch.tensor(d_pos, dtype=torch.long),
            torch.tensor(d_mul, dtype=torch.float32),
            torch.tensor(DIGIT_TOKEN_IDS, dtype=torch.long),
            is_obb=True,
            huber_beta=0.02,
            obb_edge_weight=0.0,
        )
        self.assertLess(float(loss.item()), 1e-5)
        loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_vac_obs_boost_scales_grid_and_decision_tokens(self):
        tok = _DigitAwareTokenizer()
        text = "<tool_call>\n<function=crop_zoom>\n<parameter=region_id>\nG4_R3_C5\n</parameter>\n</function>\n</tool_call>"
        ids = tok.encode(text)
        scales = [1.0] * len(ids)
        apply_vac_obs_boost(ids, scales, tok, grid_boost=1.4, dec_boost=1.1)
        self.assertTrue(any(abs(w - 1.4) < 1e-6 for w in scales))
        self.assertTrue(any(abs(w - 1.1) < 1e-6 for w in scales))


if __name__ == "__main__":
    unittest.main()
