"""Fast checks for the coded art and timeline, without a CUDA device."""

import unittest
import numpy as np
import handheld
import ink
import pinions
from canvas import W, H
from encode import FPS, FRAMES


class FlightTests(unittest.TestCase):
    def test_delivery(self):
        self.assertEqual((W, H), (3840, 2160))
        self.assertEqual(FRAMES, 44 * FPS)
        self.assertEqual((W // 320, H // 180), (12, 12))

    def test_wing_cycle(self):
        for phase in np.linspace(0, 2 * np.pi, 49):
            pose = pinions.pose(phase)
            self.assertTrue(np.isfinite(pose).all())
            np.testing.assert_allclose(pose, pinions.pose(phase + 2 * np.pi), atol=1e-7)

    def test_pixel_chapter(self):
        for k in [-11, 0, 52, 97, 191, 202]:
            a = handheld.pixel(k)
            self.assertEqual(a.shape, (180, 320, 3))
            self.assertEqual(a.dtype, np.uint8)
            self.assertGreater(np.std(a), 12)

    def test_ink(self):
        a = ink.cell(308, (500, 250, 0, 0, 1))
        self.assertEqual(a.shape, (H, W, 4))
        self.assertEqual(a[:, :, 3].max(), 255)
        self.assertFalse(a[[0, -1], :, 3].any())


if __name__ == "__main__":
    unittest.main()
