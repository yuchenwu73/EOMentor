"""Source-image views, fixed crop windows and crop-to-image geometry."""

import math
import os
import re

from PIL import Image, ImageDraw, ImageOps

from eomentor import crops
from eomentor.crops import resize_to_pixel_budget

from .records import IMG_ROOT, OBB_SETS

Image.MAX_IMAGE_PIXELS = None


SMALL_TARGET_MAX_FRACTION = 0.10

ZOOM_RENDER_MIN_SIDE = 1024

ZOOM_RENDER_MAX_SIDE = 1024

MODEL_IMAGE_MAX_PIXELS = crops.MAX_PIXELS

FINE_TILE_MIN_LONG_SIDE = 3000

TILE_DIVISOR = 8

TILE_SPAN = 2

TILE_IDS = (
    [f"G16_R{r}_C{c}" for r in range(31) for c in range(31)]
    + [f"G8_R{r}_C{c}" for r in range(15) for c in range(15)]
    + [f"G4_R{r}_C{c}" for r in range(7) for c in range(7)]
    + [f"G2_R{r}_C{c}" for r in range(3) for c in range(3)]
)


# Measure target size relative to the source image, independent of its dataset or resolution.
def is_small_target(rec):
    W, H = rec["image_size"]
    x1, y1, x2, y2 = rec["bbox"]
    return max(x2 - x1, y2 - y1) < max(W, H) * SMALL_TARGET_MAX_FRACTION


def resize_zoom_crop(
    crop,
    min_side=ZOOM_RENDER_MIN_SIDE,
    max_side=ZOOM_RENDER_MAX_SIDE,
    max_pixels=MODEL_IMAGE_MAX_PIXELS,
):
    """Render a demonstration crop with the offline 1024-pixel default."""
    return crops.resize_zoom_crop(
        crop, min_side=min_side, max_side=max_side, max_pixels=max_pixels
    )


def uses_fine_tile_grid(rec):
    return (
        rec.get("dataset") in OBB_SETS
        and max(rec["image_size"]) >= FINE_TILE_MIN_LONG_SIDE
        and is_small_target(rec)
    )


# High-resolution OBB examples can include the finer grid of one-sixteenth-width windows.
_HORIZONTAL = (
    "far-left",
    "left",
    "left-centre",
    "central",
    "right-centre",
    "right",
    "far-right",
)
_VERTICAL = (
    "upper",
    "upper-middle",
    "upper-central",
    "central",
    "lower-central",
    "lower-middle",
    "lower",
)


def _tile(size, grid, row, col):
    """Return a half-stride grid window in source pixels and its teacher-facing description."""
    width, height = size
    divisor = 2 * grid
    if grid == 2:
        vertical = ("upper", "central", "lower")[row]
        horizontal = ("left", "central", "right")[col]
        modifier = "broad "
    else:
        last = divisor - 2
        vertical = _VERTICAL[round(row * 6 / last)]
        horizontal = _HORIZONTAL[round(col * 6 / last)]
        modifier = {4: "", 8: "fine ", 16: "very fine "}[grid]
    return {
        "region_id": f"G{grid}_R{row}_C{col}",
        "bbox": (
            col * width / divisor,
            row * height / divisor,
            (col + 2) * width / divisor,
            (row + 2) * height / divisor,
        ),
        "evidence": f"the {modifier}{vertical} {horizontal} area of the full image",
    }


def fixed_tiles(size, include_g16=False):
    for grid in (16, 8, 4, 2) if include_g16 else (8, 4, 2):
        starts = range(2 * grid - 1)
        for row in starts:
            for col in starts:
                yield _tile(size, grid, row, col)


def select_oracle_tile(rec):
    xs = [p[0] for p in rec["poly"]]
    ys = [p[1] for p in rec["poly"]]
    tx1, ty1, tx2, ty2 = min(xs), min(ys), max(xs), max(ys)
    tcx, tcy = (tx1 + tx2) / 2, (ty1 + ty2) / 2
    candidates = []
    for tile in fixed_tiles(rec["image_size"], include_g16=uses_fine_tile_grid(rec)):
        x1, y1, x2, y2 = tile["bbox"]
        if x1 <= tx1 and y1 <= ty1 and x2 >= tx2 and y2 >= ty2:
            dist = ((x1 + x2) / 2 - tcx) ** 2 + ((y1 + y2) / 2 - tcy) ** 2
            area = (x2 - x1) * (y2 - y1)
            candidates.append((area, dist, tile["region_id"], tile))
    return min(candidates)[3] if candidates else None


# Resolve a discrete window ID against the grids available for this image.
def fixed_tile_by_id(size, region_id):
    match = re.fullmatch(r"G(2|4|8|16)_R(0|[1-9][0-9]?)_C(0|[1-9][0-9]?)", region_id)
    if match:
        grid, row, col = map(int, match.groups())
        if row < 2 * grid - 1 and col < 2 * grid - 1:
            return _tile(size, grid, row, col)
    raise ValueError(f"unknown_fixed_tile:{region_id}")


def integer_crop_box(region, image_size):
    W, H = image_size
    x1, y1, x2, y2 = region
    return (
        max(0, math.floor(x1)),
        max(0, math.floor(y1)),
        min(W, math.ceil(x2)),
        min(H, math.ceil(y2)),
    )


# Map a horizontal box from the crop's 0–1000 range to the full image's 0–1000 range.
def tile_norm_hbb_to_full(box, crop_box, image_size):
    if box is None:
        return None
    if not (
        isinstance(box, list)
        and len(box) == 4
        and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 1000
            for v in box
        )
    ):
        raise ValueError("bad_tile_norm_hbb")
    rx1, ry1, rx2, ry2 = crop_box
    W, H = image_size
    cw, ch = rx2 - rx1, ry2 - ry1
    px = [
        rx1 + box[0] / 1000 * cw,
        ry1 + box[1] / 1000 * ch,
        rx1 + box[2] / 1000 * cw,
        ry1 + box[3] / 1000 * ch,
    ]
    return [
        max(0, min(1000, round(px[0] / W * 1000))),
        max(0, min(1000, round(px[1] / H * 1000))),
        max(0, min(1000, round(px[2] / W * 1000))),
        max(0, min(1000, round(px[3] / H * 1000))),
    ]


# Map the relocation point from the crop's normalized coordinates to full-image coordinates.
def tile_norm_point_to_full(point, crop_box, image_size):
    if point is None:
        return None
    if not (
        isinstance(point, list)
        and len(point) == 2
        and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 1000
            for v in point
        )
    ):
        raise ValueError("bad_tile_norm_point")
    rx1, ry1, rx2, ry2 = crop_box
    W, H = image_size
    px = rx1 + point[0] / 1000 * (rx2 - rx1)
    py = ry1 + point[1] / 1000 * (ry2 - ry1)
    return [
        max(0, min(1000, round(px / W * 1000))),
        max(0, min(1000, round(py / H * 1000))),
    ]


# Return an unmarked crop with its integer source-pixel bounds and grid metadata.
def _read_source(rec):
    with Image.open(os.path.join(IMG_ROOT, rec["image_path"])) as image:
        return image.convert("RGB")


def _render_tile(source, tile, image_size, min_side, max_side):
    crop_box = integer_crop_box(tile["bbox"], image_size)
    crop, _ = resize_zoom_crop(
        source.crop(crop_box), min_side=min_side, max_side=max_side
    )
    return crop, crop_box


def render_fixed_tile(
    rec, region_id, min_side=ZOOM_RENDER_MIN_SIDE, max_side=ZOOM_RENDER_MAX_SIDE
):
    tile = fixed_tile_by_id(rec["image_size"], region_id)
    crop, crop_box = _render_tile(
        _read_source(rec), tile, rec["image_size"], min_side, max_side
    )
    return crop, crop_box, tile


# Draw the annotation after applying the scale and offset of this view.
def draw_target(im, rec, scale, offset=(0, 0)):
    d = ImageDraw.Draw(im)
    w = max(3, round(max(im.size) / 400))
    ox, oy = offset
    if rec["dataset"] in OBB_SETS:
        pts = [((x - ox) * scale, (y - oy) * scale) for x, y in rec["poly"]]
        d.polygon(pts, outline=(255, 0, 0), width=w)
    else:
        x1, y1, x2, y2 = rec["bbox"]
        d.rectangle(
            (
                (x1 - ox) * scale,
                (y1 - oy) * scale,
                (x2 - ox) * scale,
                (y2 - oy) * scale,
            ),
            outline=(255, 0, 0),
            width=w,
        )
    return im


def render_views(rec, mark=True, include_target_crop=None):
    if include_target_crop is None:
        include_target_crop = mark
    im = _read_source(rec)
    W, H = im.size
    x1, y1, x2, y2 = rec["bbox"]
    tgt_side = max(x2 - x1, y2 - y1)
    put = (
        (lambda i, s, o=(0, 0): draw_target(i, rec, s, o))
        if mark
        else (lambda i, s, o=(0, 0): i)
    )

    full, full_scale = resize_to_pixel_budget(im)
    if not include_target_crop:
        state = (
            "at native size"
            if full_scale == 1.0
            else "downsampled to the student pixel budget"
        )
        return (
            [put(full, full_scale)],
            f"one aerial/satellite image from {W}x{H} pixels, {state} (x to the right, y downward)",
        )

    g = put(full, full_scale)
    win = max(1024.0, 6.0 * tgt_side)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    cx1 = min(max(cx - win / 2, 0), W - win) if W > win else 0
    cy1 = min(max(cy - win / 2, 0), H - win) if H > win else 0
    crop = im.crop(
        (round(cx1), round(cy1), round(cx1 + min(win, W)), round(cy1 + min(win, H)))
    )
    crop, sl = resize_zoom_crop(crop)
    note = (
        f"two views of one {W}x{H}-pixel satellite image: first the full image downsampled, "
        f"second a zoomed crop centered on the target (x to the right, y downward)"
    )
    return [g, put(crop, sl, (cx1, cy1))], note


# Provide the proposal teacher with visual evidence and an annotated locator view.
def render_proposal_views(rec):
    W, H = rec["image_size"]
    source = _read_source(rec)
    full, scale = resize_to_pixel_budget(source)
    marked = draw_target(full.copy(), rec, scale)
    if is_small_target(rec):
        tile = select_oracle_tile(rec)
        if tile is not None:
            locator = ImageOps.grayscale(marked).convert("RGB")
            clean_tile, crop_box = _render_tile(
                source,
                tile,
                rec["image_size"],
                ZOOM_RENDER_MIN_SIDE,
                ZOOM_RENDER_MAX_SIDE,
            )
            note = (
                f"three student-pixel-budget views of one {W}x{H}-pixel aerial/satellite "
                f"image: first the CLEAN full image, second the CLEAN fixed zoom tile "
                f"{tile['region_id']} covering {tile['evidence']}, third the GRAYSCALE "
                "downsampled full image with the target outlined"
            )
            meta = {
                "policy": "fixed_tile",
                "region_id": tile["region_id"],
                "crop_box": list(crop_box),
            }
            return [full, clean_tile, locator], note, meta

    note = (
        f"two aligned student-pixel-budget views of one {W}x{H}-pixel aerial/satellite image: "
        "first the CLEAN colour view, second the same colour view with the target outlined"
    )
    return [full, marked], note, {"policy": "full"}


# Return the unmarked inference view and the coordinate frame for interpreting the teacher's point.
def render_verification_views(rec):
    source = _read_source(rec)
    full, _ = resize_to_pixel_budget(source)
    meta = rec.get("proposal_view")
    if not isinstance(meta, dict) or meta.get("policy") == "full":
        W, H = rec["image_size"]
        note = f"one CLEAN full view of a {W}x{H}-pixel aerial/satellite image"
        return [full], note, None
    if meta.get("policy") != "fixed_tile" or not isinstance(meta.get("region_id"), str):
        raise ValueError("bad_proposal_view")
    tile = fixed_tile_by_id(rec["image_size"], meta["region_id"])
    tile_image, crop_box = _render_tile(
        source, tile, rec["image_size"], ZOOM_RENDER_MIN_SIDE, ZOOM_RENDER_MAX_SIDE
    )
    if meta.get("crop_box") != list(crop_box):
        raise ValueError("proposal_tile_mismatch")
    W, H = rec["image_size"]
    note = (
        f"two CLEAN views of one {W}x{H}-pixel aerial/satellite image: first the full "
        f"image, second fixed zoom tile {tile['region_id']} covering {tile['evidence']}"
    )
    frame = {"region_id": tile["region_id"], "crop_box": list(crop_box)}
    return [full, tile_image], note, frame
