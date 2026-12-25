"""Grounding messages, tool-call validation, and output parsing."""
from __future__ import annotations

import copy
import re

from eomentor.crops import MAX_PIXELS as MAX_PIXELS
from eomentor.serialization import strict_json

from .geometry import TILE_PATTERN, box_polygon, tile_box

MAX_SOURCE_PIXELS = 150_000_000


SYSTEM = (
    "You are a remote sensing visual grounding agent. Follow the requested Mode and output "
    "exactly one box of the requested type inside <answer>...</answer>. Any reasoning before "
    "the answer must be inside <think>...</think> and use at most two visual cues. If a crop "
    "tool is available, call it at most once. Without a crop, use norm1000 coordinates relative "
    "to the full image. After crop_zoom returns an image, use norm1000 coordinates relative to "
    "the returned crop, never the full image."
)


SYSTEM_ZEROSHOT = (
    "You are a remote sensing visual grounding assistant. Locate the object described by the query "
    "in the image and output exactly one answer with no reasoning or other text. Use the output type "
    "requested by the user. For HBB, output "
    "<answer><hbb>[x1,y1,x2,y2]</hbb></answer>, where (x1,y1) is the top-left corner and "
    "(x2,y2) is the bottom-right corner. For OBB, output "
    "<answer><obb>[x1,y1,x2,y2,x3,y3,x4,y4]</obb></answer>, with the four corners in "
    "clockwise or counterclockwise boundary order; output the OBB directly without an intermediate HBB. "
    "All coordinates must be normalized integers from 0 to 1000 relative to the full image. The x-axis "
    "runs from left to right and the y-axis runs from top to bottom. The symbols x1 through y4 are schema "
    "labels only: replace them with integer coordinates. The square brackets are literal required output "
    "characters. Inside <hbb>, output exactly one JSON array of four integers. Inside <obb>, output "
    "exactly one flat JSON array of eight integers, never nested lists or multiple boxes."
)


ZOOM_TOOL = [{"type": "function", "function": {
    "name": "crop_zoom",
    "description": "Open one fixed overlapping tile and return its higher-resolution crop.",
    "parameters": {"type": "object", "properties": {"region_id": {
        "type": "string", "pattern": TILE_PATTERN,
        "description": "G16_Rr_Cc uses r,c 0-30; G8 uses 0-14; G4 uses 0-6; "
                       "G2 uses 0-2. The tool rejects every other value.",
    }}, "required": ["region_id"]},
}}]


def parse_answer(text, target_type):
    """Accept a single typed answer outside the reasoning block and validate its normalized coordinates."""
    if text.count("<answer>") != 1 or text.count("</answer>") != 1:
        raise ValueError("missing_or_multiple_answer")
    answer = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if answer is None:
        raise ValueError("bad_answer_tags")
    before = text[:answer.start()]
    if before.rfind("<think>") > before.rfind("</think>"):
        raise ValueError("answer_inside_think")
    body = re.fullmatch(rf"\s*<{target_type}>\s*(.*?)\s*</{target_type}>\s*", answer[1], re.DOTALL)
    if body is None or target_type not in {"hbb", "obb"}:
        raise ValueError("wrong_answer_type")
    payload = body[1].strip()
    if target_type == "hbb" and payload.startswith("<|box_start|>") and payload.endswith("<|box_end|>"):
        payload = payload[len("<|box_start|>"):-len("<|box_end|>")].strip()
    if target_type == "hbb" and payload.startswith("("):
        # Older HBB responses stored two coordinate pairs; both forms go through the same integer checks.
        pair = re.fullmatch(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*,\s*"
                            r"\(\s*(\d+)\s*,\s*(\d+)\s*\)", payload)
        if pair is None:
            raise ValueError("bad_hbb_pairs")
        values = [int(v) for v in pair.groups()]
    else:
        values = strict_json(payload)
    if (not isinstance(values, list)
            or any(type(v) is not int or not 0 <= v <= 1000 for v in values)):
        raise ValueError("not_norm1000_integers")

    box_polygon(values, target_type, strict=target_type == "hbb")
    return values


def geobox_prompt(query, target_type):
    schema = ('{"horizontal_bbox": [x1, y1, x2, y2]}' if target_type == "hbb" else
              '{"oriented_bbox": [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]}')
    kind = "horizontal" if target_type == "hbb" else "oriented"
    return (f"Locate the instance that matches the description: [{query}]. Report {kind} bbox "
            f"coordinates in following JSON format:\n```json\n[\n\t{schema}\n]\n```")


def parse_geobox_answer(text, target_type):
    """Read the baseline's native box syntax before applying the shared geometry checks."""
    snippets = re.findall(r"\[[\s\S]*?\{[\s\S]*?\}[\s\S]*?\]", text.replace("```json", "").replace("```", ""))
    # GeoBox-R1 takes the first HBB block and searches OBB blocks from the end.
    snippets = snippets[:1] if target_type == "hbb" else list(reversed(snippets))
    key = "horizontal_bbox" if target_type == "hbb" else "oriented_bbox"
    for snippet in snippets:
        try:
            data = strict_json(snippet)
            values = data[0][key]
            if target_type == "obb":
                if len(values) != 4 or any(not isinstance(v, list) or len(v) != 2 for v in values):
                    continue
                values = [v for point in values for v in point]
            box_polygon(values, target_type, strict=target_type == "hbb")
            if any(not 0 <= v <= 1000 for v in values):
                continue
            return values
        except (ValueError, TypeError, KeyError, IndexError):
            continue
    raise ValueError("invalid_geobox_answer")


def answer_parser(prompt_style):
    if prompt_style == "geobox":
        return parse_geobox_answer
    if prompt_style in {"eomentor", "zeroshot"}:
        return parse_answer
    raise ValueError("unknown_prompt_style")


def build_request(sample, protocol, prompt_style="eomentor"):
    """Construct student-visible messages and expose the crop tool according to the evaluation protocol."""
    if protocol not in {"full", "agent", "adaptive", "oracle-tile"}:
        raise ValueError("unknown_protocol")
    if prompt_style not in {"eomentor", "zeroshot", "geobox"}:
        raise ValueError("unknown_prompt_style")
    if prompt_style == "geobox":
        if protocol != "full":
            raise ValueError("geobox_prompt_requires_full_protocol")
        return {"messages": [{"role": "user", "content": "<image>" + geobox_prompt(sample["query"], sample["target_type"])}],
                "images": [str(sample["image_path"])], "tools": []}
    if prompt_style == "zeroshot":
        if protocol != "full":
            raise ValueError("zeroshot_prompt_requires_full_protocol")
        return {
            "messages": [{"role": "system", "content": SYSTEM_ZEROSHOT}, {"role": "user", "content":
                f"<image>\nQuery: {sample['query'].strip()}\nOutput type: {sample['target_type']}"}],
            "images": [str(sample["image_path"])],
            "tools": [],
        }
    # Both full and adaptive use the historical route label. Only the attached tool schema enables cropping.
    mode = "route" if protocol in {"full", "adaptive"} else "zoom"
    return {
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content":
            f"<image>\nQuery: {sample['query'].strip()}\nOutput type: {sample['target_type']}\nMode: {mode}"}],
        "images": [str(sample["image_path"])],
        "tools": [] if protocol == "full" else copy.deepcopy(ZOOM_TOOL),
    }


def parse_tool_call(text):
    """Decode exactly one complete crop request and validate its grid address before rendering."""
    if "<tool_call" not in text and "</tool_call>" not in text:
        return None
    if text.count("<tool_call>") != 1 or text.count("</tool_call>") != 1:
        raise ValueError("malformed_or_multiple_tool_calls")
    match = re.search(r"<tool_call>(.*?)</tool_call>", text, re.DOTALL)
    if match is None or "<answer>" in text:
        raise ValueError("tool_and_answer_or_bad_tags")
    before = text[:match.start()]
    if before.rfind("<think>") > before.rfind("</think>"):
        raise ValueError("tool_call_inside_think")
    body = match[1].strip()
    if body.startswith("{"):
        call = strict_json(body)
    else:
        xml = re.fullmatch(r"<function=crop_zoom>\s*<parameter=region_id>\s*([^<>]+?)\s*"
                           r"</parameter>\s*</function>", body, re.DOTALL)
        if xml is None:
            raise ValueError("invalid_tool_xml")
        call = {"name": "crop_zoom", "arguments": {"region_id": xml[1].strip()}}
    if (not isinstance(call, dict) or set(call) != {"name", "arguments"}
            or call["name"] != "crop_zoom" or not isinstance(call["arguments"], dict)
            or set(call["arguments"]) != {"region_id"}):
        raise ValueError("invalid_tool_schema")
    tile_box((1000, 1000), call["arguments"]["region_id"])
    return call


def typed_route_valid(turns):
    """Check the syntax of bounded cue steps separately from the geometric score."""
    blocks = [block for turn in turns for block in re.findall(r"<think>(.*?)</think>", turn["text"], re.DOTALL)]
    steps = [line.strip() for block in blocks for line in block.splitlines() if line.strip()]
    if not 1 <= len(steps) <= 2:
        return False
    pattern = (r"Step (\d+) \(scope=(global|region|object), "
               r"cue=(appearance|location|scale_shape|relation|axis_orientation), "
               r"action=(observe|zoom|emit)\):\s*\S.*")
    parsed = []
    for step in steps:
        match = re.fullmatch(pattern, step)
        if match is None:
            return False
        parsed.append(match)
    scopes = {"global": 0, "region": 1, "object": 2}
    return (all(int(p[1]) == i + 1 for i, p in enumerate(parsed))
            and len({p[3] for p in parsed}) == len(parsed)
            and [scopes[p[2]] for p in parsed] == sorted(scopes[p[2]] for p in parsed)
            and all(p[4] == ("zoom" if any("<tool_call>" in t["text"] for t in turns) else "observe")
                    for p in parsed[:-1])
            and parsed[-1][4] == "emit")
