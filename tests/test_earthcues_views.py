"""Regression tests for clean and marked teacher views and the fixed window contract."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from eomentor.earthcues import views


class EarthCuesViewsTests(unittest.TestCase):
    def test_each_stage_opens_the_source_once_and_preserves_clean_pixels(self):
        with (
            TemporaryDirectory() as directory,
            patch.object(views, "IMG_ROOT", directory),
        ):
            image = Image.new("RGB", (99, 63))
            image.putdata([(x, y, x + y) for y in range(63) for x in range(99)])
            image.save(Path(directory) / "scene.png")
            clean_hash = (
                "e8197822e6c20f1fa3ffe42eafbc5abd57da505844697154c81b10c055c53e6c"
            )
            examples = [
                (
                    [18, 13, 23, 17],
                    [
                        clean_hash,
                        "b61da2252cd8c4df9345f09f435aa817edc1ddf729074d87ccd50d175e803bdb",
                        "36364f0d9c56104df2c3b25f77bd77dc38fe564b17f9384dbf68c81f1dc403fa",
                    ],
                ),
                (
                    [12, 10, 52, 43],
                    [
                        clean_hash,
                        "fba225c79be81393c554de5adeeab0ca0125b4f745028bc5987f0583a8180d8c",
                    ],
                ),
            ]
            for bbox, expected in examples:
                with self.subTest(bbox=bbox):
                    x1, y1, x2, y2 = bbox
                    rec = {
                        "image_path": "scene.png",
                        "dataset": "rsvg",
                        "image_size": list(image.size),
                        "bbox": bbox,
                        "poly": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                    }
                    with patch.object(Image, "open", wraps=Image.open) as opened:
                        images, _, meta = views.render_proposal_views(rec)
                        opened.assert_called_once()
                    self.assertEqual(
                        [hashlib.sha256(im.tobytes()).hexdigest() for im in images],
                        expected,
                    )
                    rec["proposal_view"] = meta
                    with patch.object(Image, "open", wraps=Image.open) as opened:
                        clean, _, frame = views.render_verification_views(rec)
                        opened.assert_called_once()
                    self.assertEqual(
                        [hashlib.sha256(im.tobytes()).hexdigest() for im in clean],
                        expected[:-1],
                    )
                    if meta["policy"] == "fixed_tile":
                        self.assertEqual(
                            frame,
                            {"region_id": "G8_R3_C2", "crop_box": [12, 11, 25, 20]},
                        )
                    else:
                        self.assertIsNone(frame)

    def test_direct_tile_lookup_matches_generation_order(self):
        size = (611, 403)
        tiles = list(views.fixed_tiles(size, include_g16=True))
        self.assertEqual([item["region_id"] for item in tiles], views.TILE_IDS)
        for tile in tiles:
            self.assertEqual(views.fixed_tile_by_id(size, tile["region_id"]), tile)
        for value in ("G8_R15_C0", "G16_R0_C31", "G4_R01_C2", "G2_R1_C-1", "G1_R0_C0"):
            with self.assertRaises(ValueError):
                views.fixed_tile_by_id(size, value)
