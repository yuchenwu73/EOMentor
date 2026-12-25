from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import patch

from PIL import Image

from eomentor.crops import CROP_MAX_SIDE, CROP_MIN_SIDE, resize_to_pixel_budget, resize_zoom_crop
from eomentor.earthcues import views
from eomentor.grounding.rollout import render_crop


class CropRenderingTest(unittest.TestCase):
    def test_sampling_matches_the_two_published_recipes(self):
        size = (200, 200)
        count = size[0] * size[1] * 3
        pattern = bytes(range(251))
        image = Image.frombytes("RGB", size, pattern * (count // 251) + pattern[:count % 251])
        online, _ = resize_zoom_crop(image, min_side=CROP_MIN_SIDE, max_side=CROP_MAX_SIDE)
        proposal, _ = views.resize_zoom_crop(image)
        # The digests catch changes in sampling even when the output dimensions match.
        self.assertEqual(online.size, (512, 512))
        self.assertEqual(proposal.size, (1001, 1001))
        self.assertEqual(sha256(online.tobytes()).hexdigest(),
                         "48e33a0e87f48bcbf2c959aec1b9888648e3fd02655b819151186c4dd175e21b")
        self.assertEqual(sha256(proposal.tobytes()).hexdigest(),
                         "13c184c6bc8aa1711943636b783679c04a22a2dc51dddd1d37decd9bd000b2ae")

    def test_thin_window_retains_one_pixel(self):
        for size in ((5000, 1), (1, 5000)):
            with self.subTest(size=size):
                image = Image.new("RGB", size)
                crop, _ = resize_zoom_crop(image, min_side=CROP_MIN_SIDE, max_side=CROP_MAX_SIDE)
                self.assertEqual(sorted(crop.size), [1, 1024])
                capped, _ = resize_to_pixel_budget(image, max_pixels=4)
                self.assertEqual(sorted(capped.size), [1, 4])

    def test_simultaneous_requests_publish_one_complete_crop(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "scene.png"
            Image.new("RGB", (200, 200)).save(source)
            sample = {"image_size": [200, 200], "image_path": str(source)}
            # Both writers must finish encoding before either one publishes the shared crop.
            barrier = Barrier(2)
            save = Image.Image.save

            def save_together(image, *args, **kwargs):
                save(image, *args, **kwargs)
                barrier.wait(timeout=10)

            with ThreadPoolExecutor(max_workers=2) as pool, patch.object(Image.Image, "save", save_together):
                futures = [pool.submit(render_crop, sample, "G2_R0_C0", root) for _ in range(2)]
                first, second = (future.result() for future in futures)
            self.assertEqual(first, second)
            path = Path(first["path"])
            self.assertEqual(list(path.parent.iterdir()), [path])
            with Image.open(path) as crop:
                crop.verify()
