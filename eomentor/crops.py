"""Pixel dimensions and resampling shared by crop demonstrations and grounding."""

import math

MAX_PIXELS = 1_003_520
CROP_MIN_SIDE = 512
CROP_MAX_SIDE = 1024


def _fit_budget(size, max_pixels):
    width, height = size
    if width * height <= max_pixels:
        return size, 1.0
    # Scale both axes by the square root of the area ratio, then cap the rounded height.
    scale = math.sqrt(max_pixels / (width * height))
    out_width = min(max_pixels, max(1, math.floor(width * scale)))
    out_height = min(max_pixels // out_width, max(1, math.floor(height * scale)))
    return (out_width, out_height), scale


def zoom_sizes(size, min_side=CROP_MIN_SIDE, max_side=CROP_MAX_SIDE, max_pixels=MAX_PIXELS):
    """Return both integer resize dimensions and the nominal scale before pixel rounding."""
    width, height = size
    if min(width, height, min_side, max_pixels) < 1 or max_side < min_side:
        raise ValueError("Crop dimensions and pixel budget must be positive, and min_side <= max_side.")
    longest = max(size)
    scale = min(max(longest, min_side), max_side) / longest
    # Even a very narrow window must retain a pixel on its short side.
    intermediate = (max(1, round(width * scale)), max(1, round(height * scale)))
    final, budget_scale = _fit_budget(intermediate, max_pixels)
    return intermediate, final, scale * budget_scale


def resize_to_pixel_budget(image, max_pixels=MAX_PIXELS):
    """Apply the area cap to a full image and return the image and its scale."""
    if max_pixels < 1:
        raise ValueError("The pixel budget must be positive.")
    size, scale = _fit_budget(image.size, max_pixels)
    return (image if size == image.size else image.resize(size)), scale


def resize_zoom_crop(crop, *, min_side, max_side, max_pixels=MAX_PIXELS):
    """Render using the two sampling passes used to generate the training images."""
    intermediate, final, scale = zoom_sizes(crop.size, min_side, max_side, max_pixels)
    # Combining the two passes would change the pixels seen during training and inference.
    if intermediate != crop.size:
        crop = crop.resize(intermediate)
    if final != intermediate:
        crop = crop.resize(final)
    return crop, scale
