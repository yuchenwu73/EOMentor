"""ms-swift external plugin for two-round Look2Box post-training."""

from __future__ import annotations

import copy
import math
import os

import torch
from PIL import Image
from swift.template import register_template
from swift.template.templates.qwen import QwenTemplateMeta
from swift.template.vision_utils import load_image
from swift.trainers import Seq2SeqTrainer, TrainerFactory

from eomentor.look2box.losses import (
    DIGIT_TOKEN_IDS,
    apply_vac_obs_boost,
    expected_coord_smooth_l1,
    extract_box_digit_structure,
    find_subseq,
    sequence_divergence,
    weighted_sequence_ce,
)
from eomentor.sft.template_plugin import PREFIX, OnPrefixTemplate

Image.MAX_IMAGE_PIXELS = None

TEMPLATE_NAME = "eomentor_qwen3_5_look2box"
MODEL_FWD_KEYS = (
    "input_ids",
    "attention_mask",
    "position_ids",
    "text_position_ids",
    "pixel_values",
    "image_grid_thw",
    "mm_token_type_ids",
    "cu_seq_lens_q",
    "cu_seq_lens_k",
    "max_length_q",
    "max_length_k",
)


def _safe_load_pil(image_item):
    if isinstance(image_item, Image.Image):
        return image_item.convert("RGB") if image_item.mode != "RGB" else image_item
    if isinstance(image_item, dict):
        if image_item.get("bytes"):
            return load_image(image_item["bytes"])
        if image_item.get("path"):
            return load_image(image_item["path"])
        return image_item
    return load_image(image_item)


class Look2BoxTemplate(OnPrefixTemplate):
    """Encode one routed single-decision Look2Box row with optional privileged teacher messages."""

    def _encode_single(self, item: dict, return_template_inputs: bool = False, return_length: bool = False) -> dict:
        encoded = OnPrefixTemplate.encode(self, item, return_template_inputs, return_length)
        encoded.pop("_extra_kwargs", None)
        return encoded

    def encode(self, inputs, return_template_inputs=False, return_length=False):
        if not self.is_training:
            return super().encode(inputs, return_template_inputs, return_length)
        if self.packing or not isinstance(inputs, dict):
            raise ValueError("Look2BoxTemplate requires single-decision dict inputs without packing.")

        raw_imgs = list(inputs.get("images") or [])
        has_teacher_msgs = inputs.get("teacher_messages") is not None and float(inputs.get("opsd_weight", 1.0)) > 0.0
        loaded_imgs = [_safe_load_pil(im) for im in raw_imgs] if (raw_imgs and has_teacher_msgs) else raw_imgs

        s_item = {
            "messages": copy.deepcopy(inputs["messages"]),
            "images": list(loaded_imgs),
            "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True},
        }
        if inputs.get("tools") is not None:
            s_item["tools"] = copy.deepcopy(inputs["tools"])

        s_enc = self._encode_single(s_item, return_template_inputs, return_length)
        s_ids = s_enc["input_ids"]
        s_lbls = s_enc["labels"]

        active_pos = [i for i, lbl in enumerate(s_lbls) if lbl != -100]
        if not active_pos:
            raise ValueError(f"No supervised tokens in row {inputs.get('id')}.")
        first_sup = active_pos[0]
        tail_len = len(s_ids) - first_sup
        tail_ids = s_ids[first_sup:]
        tail_scale = [float(lbl != -100) for lbl in s_lbls[first_sup:]]

        turn_kind = inputs.get("turn_kind", "box")
        role = inputs.get("role", "anchor")
        target_type = inputs.get("target_type", "hbb")
        suffix_prefix = inputs.get("supervise_suffix_prefix")
        use_place_weights = bool(inputs.get("digit_place_weights", False))
        use_coord_loss = bool(inputs.get("enable_coord_loss", False))

        # Apply GSC reliable-prefix masking when the target box strictly extends the prefix.
        if suffix_prefix is not None and turn_kind.endswith("box"):
            full_text = inputs["messages"][-1]["content"]
            if (
                isinstance(full_text, str)
                and full_text.startswith(PREFIX)
                and suffix_prefix.startswith(PREFIX)
                and full_text.startswith(suffix_prefix)
                and len(suffix_prefix) < len(full_text)
            ):
                body_ids = self.tokenizer.encode(full_text[len(PREFIX) :], add_special_tokens=False)
                pref_ids = self.tokenizer.encode(suffix_prefix[len(PREFIX) :], add_special_tokens=False)
                if body_ids[: len(pref_ids)] == pref_ids:
                    pos = find_subseq(tail_ids, body_ids)
                    if pos is not None and any(tail_scale[pos + len(pref_ids) : pos + len(body_ids)]):
                        for j in range(pos, pos + len(pref_ids)):
                            tail_scale[j] = 0.0
                            s_lbls[first_sup + j] = -100

        if turn_kind == "vac_obs":
            apply_vac_obs_boost(
                tail_ids,
                tail_scale,
                self.tokenizer,
                grid_boost=float(inputs.get("vac_grid_boost", 1.4)),
                dec_boost=float(inputs.get("vac_decision_boost", 1.1)),
            )

        coord_infos = []
        if turn_kind.endswith("box") and target_type in ("hbb", "obb"):
            coord_infos = extract_box_digit_structure(
                tail_ids,
                tail_scale,
                self.tokenizer,
                target_type,
                apply_place_weights=use_place_weights,
            )
            if not use_coord_loss:
                coord_infos = []

        t_enc = None
        if has_teacher_msgs:
            t_item = {
                "messages": copy.deepcopy(inputs["teacher_messages"]),
                "images": list(loaded_imgs),
                "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True},
            }
            if inputs.get("tools") is not None:
                t_item["tools"] = copy.deepcopy(inputs["tools"])
            t_enc = self._encode_single(t_item, False, False)
            if t_enc["input_ids"][-tail_len:] != s_ids[-tail_len:]:
                raise ValueError(f"Student and teacher response tokens differ on {inputs.get('id')}.")
            t_enc.pop("pixel_values", None)

        tail_targets = [
            int(s_ids[first_sup + k]) if (s_lbls[first_sup + k] != -100 and tail_scale[k] > 0) else -100
            for k in range(tail_len)
        ]

        s_enc["_l2b_meta"] = {
            "tail_len": tail_len,
            "tail_targets": tail_targets,
            "tail_scale": tail_scale,
            "coord_infos": coord_infos,
            "sample_weight": float(inputs.get("sample_weight", 1.0)),
            "ce_weight": float(inputs.get("ce_weight", 1.0)),
            "opsd_weight": float(inputs.get("opsd_weight", 1.0)),
            "coord_weight": float(inputs.get("coord_weight", 0.0)),
            "turn_kind": turn_kind,
            "role": role,
            "t_enc": t_enc,
            "is_obb": (target_type == "obb"),
        }
        if return_length:
            s_enc["lengths"] = [len(s_ids)]
        return s_enc

    def data_collator(self, batch, *, padding_to=None):
        if not self.is_training:
            return super().data_collator(batch, padding_to=padding_to)
        if len(batch) != 1:
            raise ValueError(f"Look2BoxTemplate requires per_device_train_batch_size=1 (got {len(batch)}).")

        row = dict(batch[0])
        meta = row.pop("_l2b_meta")
        out = super().data_collator([row], padding_to=padding_to)

        out["l2b_tail_len"] = torch.tensor(meta["tail_len"], dtype=torch.long)
        out["l2b_tail_targets"] = torch.tensor(meta["tail_targets"], dtype=torch.long)
        out["l2b_tail_scale"] = torch.tensor(meta["tail_scale"], dtype=torch.float32)
        out["l2b_weights"] = torch.tensor(
            [meta["sample_weight"], meta["ce_weight"], meta["opsd_weight"], meta["coord_weight"]],
            dtype=torch.float32,
        )

        c_infos = meta["coord_infos"]
        if c_infos:
            c_idx_list, d_pos_list, d_mul_list = [], [], []
            targets = [c["target_val"] for c in c_infos]
            for ci, c in enumerate(c_infos):
                for k_pos, mul in c["digits"]:
                    c_idx_list.append(ci)
                    d_pos_list.append(k_pos)
                    d_mul_list.append(mul)
            out["l2b_coord_targets"] = torch.tensor(targets, dtype=torch.float32)
            out["l2b_digit_cidx"] = torch.tensor(c_idx_list, dtype=torch.long)
            out["l2b_digit_pos"] = torch.tensor(d_pos_list, dtype=torch.long)
            out["l2b_digit_mul"] = torch.tensor(d_mul_list, dtype=torch.float32)

        if meta["t_enc"] is not None:
            t_col = super().data_collator([dict(meta["t_enc"])], padding_to=padding_to)
            for k in MODEL_FWD_KEYS:
                if k not in ("pixel_values", "image_grid_thw") and t_col.get(k) is not None:
                    out[f"t__{k}"] = t_col[k]
            out["l2b_has_priv_teacher"] = torch.tensor(1, dtype=torch.long)
        else:
            out["l2b_has_priv_teacher"] = torch.tensor(0, dtype=torch.long)

        out["l2b_is_obb"] = torch.tensor(1 if meta["is_obb"] else 0, dtype=torch.long)
        return out


register_template(
    QwenTemplateMeta(
        TEMPLATE_NAME,
        template_cls=Look2BoxTemplate,
        default_system=None,
        thinking_prefix=PREFIX,
        non_thinking_prefix="<think>\n\n</think>\n\n",
        agent_template="qwen3_5",
        is_thinking=True,
    )
)


class Look2BoxTrainer(Seq2SeqTrainer):
    """Per-decision Look2Box trainer with symmetric JSD OPSD and differentiable box regression."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model_accepts_loss_kwargs = False
        self.compute_loss_func = None
        self._kl_dir = os.environ.get("EOMENTOR_L2B_KL_DIR", "jsd")
        self._anchor_kl_dir = os.environ.get("EOMENTOR_L2B_ANCHOR_KL_DIR", self._kl_dir)
        self._huber_beta = float(os.environ.get("EOMENTOR_L2B_HUBER_BETA", "0.02"))
        self._obb_edge_weight = float(os.environ.get("EOMENTOR_L2B_OBB_EDGE_WEIGHT", "0.0"))
        self._digit_ids_cache: dict[torch.device, torch.Tensor] = {}
        self._metrics_acc: dict[str, list[float]] = {
            "loss_ce": [0.0, 0.0],
            "loss_opsd": [0.0, 0.0],
            "loss_reg": [0.0, 0.0],
            "loss_coord": [0.0, 0.0],
            "token_acc": [0.0, 0.0],
        }

    def _record_metric(self, key: str, val: float) -> None:
        acc = self._metrics_acc.get(key)
        if acc is not None and math.isfinite(val):
            acc[0] += float(val)
            acc[1] += 1.0

    def log(self, logs: dict[str, float], *args, **kwargs) -> None:
        if self.model.training:
            for k, acc in self._metrics_acc.items():
                if acc[1] > 0:
                    logs[k] = round(acc[0] / acc[1], 6)
                    acc[0] = 0.0
                    acc[1] = 0.0
        return super().log(logs, *args, **kwargs)

    def _get_digit_ids(self, device: torch.device) -> torch.Tensor:
        if device not in self._digit_ids_cache:
            self._digit_ids_cache[device] = torch.tensor(DIGIT_TOKEN_IDS, dtype=torch.long, device=device)
        return self._digit_ids_cache[device]

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        inputs = dict(inputs)
        tail_len = int(inputs.pop("l2b_tail_len").item())
        tail_targets = inputs.pop("l2b_tail_targets")
        tail_scale = inputs.pop("l2b_tail_scale")
        sample_w, ce_w, opsd_w, coord_w = [float(x) for x in inputs.pop("l2b_weights").tolist()]
        has_priv_teacher = int(inputs.pop("l2b_has_priv_teacher").item()) == 1
        is_obb = int(inputs.pop("l2b_is_obb").item()) == 1

        coord_targets = inputs.pop("l2b_coord_targets", None)
        digit_cidx = inputs.pop("l2b_digit_cidx", None)
        digit_pos = inputs.pop("l2b_digit_pos", None)
        digit_mul = inputs.pop("l2b_digit_mul", None)
        t_inputs = {k[3:]: inputs.pop(k) for k in list(inputs.keys()) if k.startswith("t__")}

        for unused in ("labels", "logits_to_keep", "loss_scale", "compute_loss_func", "channel"):
            inputs.pop(unused, None)

        s_fwd = {k: inputs[k] for k in MODEL_FWD_KEYS if k in inputs and inputs[k] is not None}
        s_out = model(**s_fwd, logits_to_keep=tail_len + 1)
        s_pred_logits = s_out.logits[0, :-1, :]
        active_mask = (tail_targets != -100) & (tail_scale > 0)

        device = s_pred_logits.device
        total_loss = torch.zeros((), dtype=torch.float32, device=device)

        with torch.no_grad():
            if active_mask.any():
                preds = s_pred_logits[active_mask].argmax(dim=-1)
                acc = (preds == tail_targets[active_mask]).float().mean()
                self._record_metric("token_acc", float(acc.item()))

        if ce_w > 0.0 and active_mask.any():
            loss_ce = weighted_sequence_ce(s_pred_logits, tail_targets, tail_scale, active_mask)
            total_loss = total_loss + ce_w * loss_ce
            self._record_metric("loss_ce", float(loss_ce.detach().item()))

        if opsd_w > 0.0 and active_mask.any():
            unwrapped = self.accelerator.unwrap_model(model)
            if has_priv_teacher:
                t_fwd = dict(t_inputs)
                for vis_key in ("pixel_values", "image_grid_thw"):
                    if vis_key in s_fwd:
                        t_fwd[vis_key] = s_fwd[vis_key]
            else:
                t_fwd = s_fwd

            was_training = unwrapped.training
            with torch.no_grad(), unwrapped.disable_adapter():
                unwrapped.eval()
                t_pred_logits = unwrapped(**t_fwd, logits_to_keep=tail_len + 1).logits[0, :-1, :].detach()
            unwrapped.train(was_training)

            mode = self._kl_dir if has_priv_teacher else self._anchor_kl_dir
            loss_opsd = sequence_divergence(s_pred_logits, t_pred_logits, active_mask, mode=mode)
            total_loss = total_loss + opsd_w * loss_opsd
            self._record_metric("loss_opsd" if has_priv_teacher else "loss_reg", float(loss_opsd.detach().item()))

        if (
            coord_w > 0.0
            and coord_targets is not None
            and digit_cidx is not None
            and digit_pos is not None
            and digit_mul is not None
            and coord_targets.numel() > 0
        ):
            loss_coord = expected_coord_smooth_l1(
                s_pred_logits,
                coord_targets,
                digit_cidx,
                digit_pos,
                digit_mul,
                self._get_digit_ids(device),
                is_obb=is_obb,
                huber_beta=self._huber_beta,
                obb_edge_weight=self._obb_edge_weight,
            )
            total_loss = total_loss + coord_w * loss_coord
            self._record_metric("loss_coord", float(loss_coord.detach().item()))

        final_loss = sample_w * total_loss
        return (final_loss, s_out) if return_outputs else final_loss


TrainerFactory.TRAINER_MAPPING["causal_lm"] = __name__ + ".Look2BoxTrainer"
