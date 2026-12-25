"""Crop-grid bounds, coordinate transforms, and continuous HBB and rotated-box IoU."""
from __future__ import annotations

import math
import re
from functools import lru_cache

EPS = 1e-9


IOU_CONTRACT = "continuous-hbb-riou-obb-v2"


SHAPELY_VERSION = "2.1.2"


GEOS_VERSION = "3.13.1"


TILE_PATTERN = (
    r"^(?:G16_R(?:[0-9]|[12][0-9]|30)_C(?:[0-9]|[12][0-9]|30)|"
    r"G8_R(?:[0-9]|1[0-4])_C(?:[0-9]|1[0-4])|"
    r"G4_R[0-6]_C[0-6]|G2_R[0-2]_C[0-2])$"
)


def cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


@lru_cache(maxsize=1)
def _shapely_backend():
    """Require the reference geometry engine before computing oriented overlaps."""
    try:
        import shapely
    except ImportError as exc:
        raise RuntimeError("OBB scoring requires Shapely from requirements.txt.") from exc
    if shapely.__version__ != SHAPELY_VERSION:
        raise RuntimeError(f"Expected Shapely {SHAPELY_VERSION}, found {shapely.__version__}.")
    if shapely.geos_version_string != GEOS_VERSION:
        raise RuntimeError(f"Expected GEOS {GEOS_VERSION}, found {shapely.geos_version_string}. Install the official wheel.")
    return shapely


def scoring_contract():
    backend = _shapely_backend()
    return {"contract": IOU_CONTRACT, "hbb": "continuous_xyxy_direct_formula",
            "obb": "geobox_r1_riou_centroid_sorted_shapely_polygon", "shapely_version": backend.__version__,
            "geos_version": backend.geos_version_string, "precision_grid": 0.0,
            "coordinate_frame": "full_image_float_pixels",
            "invalid_geometry": "hbb_reject; obb_centroid_sort_then_invalid_polygon_scores_zero",
            "invalid_gt": "kept_in_official_denominator_iou_zero; valid_gt_subset_reported"}


def box_polygon(values, target_type, strict=True):
    """Convert either box format to four vertices. Strict mode validates ground-truth geometry."""
    expected = {"hbb": 4, "obb": 8}.get(target_type)
    if (expected is None or not isinstance(values, (list, tuple)) or len(values) != expected
            or any(isinstance(v, bool) or not isinstance(v, (int, float))
                   or not math.isfinite(v) for v in values)):
        raise ValueError("bad_coordinates")
    if target_type == "hbb":
        x1, y1, x2, y2 = values
        if strict and (x2 <= x1 or y2 <= y1):
            raise ValueError("degenerate_hbb")
        return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    points = list(zip(values[::2], values[1::2]))
    if strict and not convex_traversal(points):
        raise ValueError("nonconvex_or_degenerate_obb")
    return points


def convex_traversal(points):
    turns = [cross(points[i], points[(i + 1) % 4], points[(i + 2) % 4]) for i in range(4)]
    return all(v > EPS for v in turns) or all(v < -EPS for v in turns)


def centroid_sorted(points):
    """Order oriented vertices by angle about their centroid before polygon intersection."""
    cx = sum(p[0] for p in points) / len(points)
    cy = sum(p[1] for p in points) / len(points)
    return sorted(points, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))


def iou(pred, gt, target_type):
    """Compute continuous-coordinate overlap; a degenerate predicted oriented box scores zero."""
    if target_type == "hbb":
        box_polygon(pred, target_type)
        box_polygon(gt, target_type)
        area_pred = (pred[2] - pred[0]) * (pred[3] - pred[1])
        area_gt = (gt[2] - gt[0]) * (gt[3] - gt[1])
        width = max(0.0, min(pred[2], gt[2]) - max(pred[0], gt[0]))
        height = max(0.0, min(pred[3], gt[3]) - max(pred[1], gt[1]))
        intersection = width * height
    else:
        backend = _shapely_backend()
        # Sort the vertices before intersection so equivalent oriented rectangles have identical overlap.
        polygon_pred = backend.Polygon(centroid_sorted(box_polygon(pred, target_type, strict=False)))
        polygon_gt = backend.Polygon(centroid_sorted(box_polygon(gt, target_type)))
        if not polygon_pred.is_valid or polygon_pred.area <= 0:
            return 0.0
        if not polygon_gt.is_valid:
            raise ValueError("invalid_gt_polygon")
        area_pred, area_gt = polygon_pred.area, polygon_gt.area

        intersection = backend.intersection(polygon_pred, polygon_gt, grid_size=0).area
    union = area_pred + area_gt - intersection
    if (not all(math.isfinite(v) for v in (area_pred, area_gt, intersection, union))
            or min(area_pred, area_gt, union) <= 0 or intersection < 0):
        raise ArithmeticError("nonfinite_or_invalid_iou_area")
    result = intersection / union
    if not -EPS <= result <= 1 + EPS:
        raise ArithmeticError("iou_outside_valid_range")
    return max(0.0, min(1.0, result))


def map_to_full(values, target_type, image_size, crop_box=None):
    """Map normalized box coordinates to continuous pixels in the original image."""
    box_polygon(values, target_type, strict=False)
    left, top, right, bottom = crop_box or (0, 0, *image_size)
    return [left + v / 1000 * (right - left) if i % 2 == 0
            else top + v / 1000 * (bottom - top) for i, v in enumerate(values)]


def tile_box(image_size, region_id):
    """Map a grid address to source pixels, rounding lower bounds down and upper bounds up."""
    if not isinstance(region_id, str) or not re.fullmatch(TILE_PATTERN, region_id):
        raise ValueError("unknown_fixed_tile")
    grid, row, col = [int(part[1:]) for part in region_id.split("_")]
    width, height = image_size
    if width <= 0 or height <= 0:
        raise ValueError("bad_image_size")

    # Floor and ceil apply to different edges so adjacent grid windows do not lose boundary pixels.
    return (math.floor(col * width / (grid * 2)), math.floor(row * height / (grid * 2)),
            min(width, math.ceil((col + 2) * width / (grid * 2))),
            min(height, math.ceil((row + 2) * height / (grid * 2))))
