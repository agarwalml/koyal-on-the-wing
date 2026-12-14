"""Rasterize the original 1600 × 900 design space at UHD resolution."""

W, H = 3840, 2160
SCALE = W / 1600
assert H == 900 * SCALE


def px(distance):
    return round(distance * SCALE)
