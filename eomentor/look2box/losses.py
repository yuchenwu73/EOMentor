"""Per-decision CE, symmetric JSD OPSD, digit place weights, and differentiable box geometry."""

from __future__ import annotations

import math
import re

import torch
import torch.nn.functional as F

from eomentor.look2box.corrections import PLACE_WEIGHTS

# Single-digit token IDs ('0'..'9') in the Qwen3.5 tokenizer vocabulary.
DIGIT_TOKEN_IDS = [15, 16, 17, 18, 19, 20, 21, 22, 23, 24]
PLACE_MULS = {1: 1.0, 2: 10.0, 3: 100.0, 4: 1000.0}


def find_subseq(seq: list[int], sub: list[int]) -> int | None:
    """Find the last starting index of sub inside seq, or None if absent."""
    n, m = len(seq), len(sub)
    if m == 0 or m > n:
        return None
    for i in range(n - m, -1, -1):
        if seq[i : i + m] == sub:
            return i
    return None


def token_char_offsets(sub_ids: list[int], tokenizer) -> tuple[str, list[tuple[int, int]]]:
    """Decode sub_ids incrementally to recover exact character spans per token."""
    text = tokenizer.decode(sub_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    offsets = []
    cur = 0
    for k in range(len(sub_ids)):
        nxt = len(
            tokenizer.decode(sub_ids[: k + 1], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        )
        offsets.append((cur, nxt))
        cur = nxt
    return text, offsets


def extract_box_digit_structure(
    tail_ids: list[int],
    tail_scale: list[float],
    tokenizer,
    target_type: str,
    *,
    apply_place_weights: bool = True,
    digit_token_ids: list[int] | None = None,
) -> list[dict]:
    """Locate integer coordinates in <hbb>/<obb>, apply normalized decimal place weights,
    and return digit metadata for differentiable expected-coordinate Smooth-L1."""
    digit_ids = digit_token_ids if digit_token_ids is not None else DIGIT_TOKEN_IDS
    id_to_digit = {tid: idx for idx, tid in enumerate(digit_ids)}
    text, offsets = token_char_offsets(tail_ids, tokenizer)
    match = re.search(rf"<{target_type}>(.*?)</{target_type}>", text, re.S)
    if not match:
        return []
    spans = [
        (match.start(1) + nm.start(), match.start(1) + nm.end(), int(nm.group(0)))
        for nm in re.finditer(r"-?\d+", match.group(1))
    ]
    expected_n = 4 if target_type == "hbb" else 8
    if len(spans) != expected_n:
        return []

    coord_infos = []
    place_raw: dict[int, float] = {}
    for c_idx, (a, b, val) in enumerate(spans):
        if val < 0 or val > 1000:
            continue
        digits_meta = []
        all_active = True
        for k, (cs, ce) in enumerate(offsets):
            if ce - cs == 1 and a <= cs < b and text[cs].isdigit():
                pos_from_right = b - cs
                tok_id = tail_ids[k]
                if tok_id not in id_to_digit:
                    all_active = False
                    break
                if tail_scale[k] <= 0:
                    all_active = False
                else:
                    place_raw[k] = PLACE_WEIGHTS.get(pos_from_right, 2.0)
                digits_meta.append((k, PLACE_MULS.get(pos_from_right, 1000.0), id_to_digit[tok_id]))
        if all_active and digits_meta:
            recon = int(round(sum(mul * dval for _, mul, dval in digits_meta)))
            if recon == val:
                coord_infos.append(
                    {
                        "coord_idx": c_idx,
                        "target_val": float(val),
                        "digits": [(k, mul) for k, mul, _ in digits_meta],
                    }
                )

    if apply_place_weights and place_raw:
        mean_w = sum(place_raw.values()) / len(place_raw)
        for k, rw in place_raw.items():
            tail_scale[k] *= rw / mean_w

    return coord_infos


def apply_vac_obs_boost(
    tail_ids: list[int],
    tail_scale: list[float],
    tokenizer,
    *,
    grid_boost: float = 1.4,
    dec_boost: float = 1.1,
) -> None:
    """Boost grid-identifier and Turn-1 decision tokens on accepted VAC observation rows."""
    if grid_boost <= 1.0 and dec_boost <= 1.0:
        return
    text, offsets = token_char_offsets(tail_ids, tokenizer)
    grid_spans = (
        [(m.start(1), m.end(1)) for m in re.finditer(r"(G(?:2|4|8|16)_R\d+_C\d+)", text)]
        if grid_boost > 1.0
        else []
    )
    dec_spans = []
    if dec_boost > 1.0:
        for pat in (r"<tool_call>", r"<answer"):
            for m in re.finditer(pat, text):
                dec_spans.append((m.start(), m.end()))
    for k, (cs, ce) in enumerate(offsets):
        if tail_scale[k] <= 0:
            continue
        if grid_spans and any(cs < b and ce > a for a, b in grid_spans):
            tail_scale[k] *= grid_boost
        elif dec_spans and any(cs < b and ce > a for a, b in dec_spans):
            tail_scale[k] *= dec_boost


def weighted_sequence_ce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    scales: torch.Tensor,
    active_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-decision normalized weighted cross-entropy over active tokens."""
    mask = active_mask if active_mask is not None else ((targets != -100) & (scales > 0))
    if not mask.any():
        return logits.sum() * 0.0
    logp = F.log_softmax(logits.float(), dim=-1)
    safe_targets = targets.clamp_min(0)
    nll = -logp.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
    denom = scales[mask].sum().clamp_min(1e-6)
    return (nll[mask] * scales[mask]).sum() / denom


def sequence_divergence(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    active_mask: torch.Tensor,
    *,
    mode: str = "jsd",
) -> torch.Tensor:
    """Per-decision mean full-vocabulary divergence (symmetric JSD, forward KL, or reverse KL)."""
    if not active_mask.any():
        return student_logits.sum() * 0.0
    s_lp = F.log_softmax(student_logits[active_mask].float(), dim=-1)
    t_lp = F.log_softmax(teacher_logits[active_mask].detach().float(), dim=-1)
    if mode == "jsd":
        m_lp = torch.logaddexp(s_lp, t_lp) - math.log(2.0)
        div = 0.5 * (
            (t_lp.exp() * (t_lp - m_lp)).sum(dim=-1) + (s_lp.exp() * (s_lp - m_lp)).sum(dim=-1)
        )
    elif mode == "forward":
        div = (t_lp.exp() * (t_lp - s_lp)).sum(dim=-1)
    elif mode == "reverse":
        div = (s_lp.exp() * (s_lp - t_lp)).sum(dim=-1)
    else:
        raise ValueError(f"Unsupported divergence mode: {mode}")
    return div.mean()


def expected_coord_smooth_l1(
    student_logits: torch.Tensor,
    coord_targets: torch.Tensor,
    digit_cidx: torch.Tensor,
    digit_pos: torch.Tensor,
    digit_mul: torch.Tensor,
    digit_ids: torch.Tensor,
    *,
    is_obb: bool = False,
    huber_beta: float = 0.02,
    obb_edge_weight: float = 0.0,
) -> torch.Tensor:
    """Differentiable expected-coordinate Smooth-L1 with 4-way cyclic alignment for OBBs."""
    device = student_logits.device
    d_logits = student_logits.index_select(0, digit_pos).index_select(-1, digit_ids).float()
    d_probs = F.softmax(d_logits, dim=-1)
    digit_vals = torch.arange(10, dtype=torch.float32, device=device)
    exp_digit = (d_probs * digit_vals).sum(dim=-1)
    pred_coords = torch.zeros_like(coord_targets, dtype=torch.float32)
    pred_coords.scatter_add_(0, digit_cidx, exp_digit * digit_mul)

    prd_f = pred_coords / 1000.0
    tgt_f = coord_targets.float() / 1000.0
    if is_obb and coord_targets.numel() == 8:
        rot_tgts = [torch.roll(tgt_f, shifts=2 * s_rot, dims=0) for s_rot in range(4)]
        c_losses = torch.stack([F.smooth_l1_loss(prd_f, rt, beta=huber_beta) for rt in rot_tgts])
        best_rot = int(torch.argmin(c_losses).item())
        loss_coord = c_losses[best_rot]
        if obb_edge_weight > 0.0:
            p_pts = prd_f.view(4, 2)
            t_pts = rot_tgts[best_rot].view(4, 2)
            p_edges = torch.roll(p_pts, shifts=-1, dims=0) - p_pts
            t_edges = torch.roll(t_pts, shifts=-1, dims=0) - t_pts
            loss_coord = loss_coord + obb_edge_weight * F.smooth_l1_loss(
                p_edges, t_edges, beta=huber_beta
            )
        return loss_coord
    return F.smooth_l1_loss(prd_f, tgt_f, beta=huber_beta)
