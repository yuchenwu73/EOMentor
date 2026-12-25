"""Enumerate legal crop actions and measure how much target context each action retains."""

from eomentor.grounding.geometry import box_polygon, tile_box

GRIDS = (16, 8, 4, 2)
MARGIN = 2.0


# Enumerate overlapping windows from finer to coarser grids.
def all_region_ids():

    return [f"G{g}_R{r}_C{c}" for g in GRIDS for r in range(2 * g - 1) for c in range(2 * g - 1)]


# Resolve the pixel bounds for a region ID before computing its size and grid position.
def region_meta(image_size, region_id):

    x1, y1, x2, y2 = tile_box(image_size, region_id)
    grid, row, col = [int(p[1:]) for p in region_id.split("_")]
    return dict(
        region_id=region_id,
        box=(x1, y1, x2, y2),
        area=(x2 - x1) * (y2 - y1),
        long=max(x2 - x1, y2 - y1),
        grid=grid,
        row=row,
        col=col,
    )


# Skip invalid or degenerate targets when deriving the vertices and axis-aligned envelope for window checks.
def gt_meta(sample):

    if not sample.get("gt_valid", True):
        return None
    points = box_polygon(sample["gt_px"], sample["target_type"])
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    left, top, right, bottom = min(xs), min(ys), max(xs), max(ys)
    if right <= left or bottom <= top:
        return None
    return dict(
        points=points,
        bbox=(left, top, right, bottom),
        long=max(right - left, bottom - top),
        center=((left + right) / 2, (top + bottom) / 2),
    )


# Containment is inclusive on all four window boundaries.
def contains(points, box):

    x1, y1, x2, y2 = box
    return all(x1 <= x <= x2 and y1 <= y <= y2 for x, y in points)


# Require full target coverage and a window long edge of at least twice the target's long edge.
def legal_windows(sample):

    gt = gt_meta(sample)
    if gt is None:
        return []
    out = []
    for rid in all_region_ids():
        m = region_meta(sample["image_size"], rid)
        if m["long"] < MARGIN * gt["long"]:
            continue
        if not contains(gt["points"], m["box"]):
            continue
        out.append(m)
    return out
