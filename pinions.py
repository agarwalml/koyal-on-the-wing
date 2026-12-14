"""Ink drawings for the flapping cycle, coordinates relative to the shoulder."""

import numpy as np, cairocffi as cc
from math import pi, sin, cos
from functools import lru_cache


@lru_cache(None)
def rgb(h):
    return tuple(v / 255 for v in bytes.fromhex(h))


def paint(c, h, edge=None, width=1.6):
    if h:
        c.set_source_rgb(*rgb(h))
        c.fill_preserve()
    if edge:
        c.set_line_width(width)
        c.set_source_rgb(*rgb(edge))
        c.stroke()
    c.new_path()


def ellipse(c, x, y, w, h, fill, ink=None, r=1.55):
    c.save()
    c.translate(x, y)
    c.scale(w, h)
    c.arc(0, 0, 1, 0, 2 * pi)
    c.restore()
    paint(c, fill, ink, r)


def path(c, fill, p, *segs, ink=None, r=1.55):
    c.move_to(*p)
    for s in segs:
        if len(s) == 2:
            c.line_to(*s)
        else:
            c.curve_to(*s)
    paint(c, fill, ink, r)


# At each key the leading edge has a pair of handles. The remaining marks are
# the tips of the primaries. During recovery the fingers come together, the
# carpus leads the tips and the span shortens.
keys = np.array(
    [
        [
            [-4, -69],
            [32, -79],
            [57, -137],
            [86, -125],
            [105, -104],
            [114, -81],
            [112, -56],
            [101, -35],
            [83, -16],
            [57, -3],
        ],
        [
            [-7, -79],
            [49, -87],
            [82, -132],
            [108, -114],
            [123, -92],
            [129, -68],
            [119, -44],
            [103, -26],
            [83, -11],
            [55, 0],
        ],
        [
            [2, -63],
            [61, -74],
            [132, -93],
            [147, -73],
            [148, -52],
            [135, -33],
            [118, -18],
            [98, -8],
            [79, 0],
            [53, 5],
        ],
        [
            [30, -30],
            [87, -29],
            [161, -23],
            [159, -9],
            [141, 1],
            [121, 8],
            [101, 11],
            [84, 13],
            [66, 14],
            [46, 13],
        ],
        [
            [33, 18],
            [110, 15],
            [155, 46],
            [146, 63],
            [126, 69],
            [108, 65],
            [89, 58],
            [73, 48],
            [57, 37],
            [40, 22],
        ],
        [
            [4, 57],
            [61, 74],
            [104, 117],
            [84, 124],
            [64, 119],
            [47, 104],
            [34, 85],
            [29, 63],
            [24, 42],
            [22, 24],
        ],
        [
            [-13, 60],
            [9, 93],
            [49, 132],
            [69, 122],
            [78, 106],
            [81, 86],
            [77, 65],
            [65, 47],
            [50, 33],
            [33, 18],
        ],
        [
            [2, 44],
            [17, 82],
            [89, 114],
            [102, 103],
            [103, 87],
            [97, 72],
            [86, 56],
            [70, 43],
            [54, 31],
            [34, 16],
        ],
        [
            [-8, 19],
            [39, 48],
            [133, 74],
            [132, 61],
            [118, 52],
            [103, 45],
            [88, 38],
            [72, 31],
            [54, 23],
            [32, 16],
        ],
        [
            [-15, -34],
            [50, -24],
            [138, 5],
            [130, 15],
            [111, 18],
            [95, 20],
            [80, 21],
            [65, 21],
            [48, 20],
            [33, 14],
        ],
        [
            [-20, -61],
            [30, -67],
            [123, -47],
            [119, -33],
            [109, -24],
            [97, -18],
            [80, -12],
            [65, -7],
            [50, -3],
            [34, 1],
        ],
        [
            [-15, -69],
            [8, -80],
            [81, -100],
            [95, -87],
            [99, -73],
            [97, -59],
            [89, -43],
            [76, -28],
            [62, -14],
            [44, -6],
        ],
    ],
    float,
)
# In the downstroke the wing turns over edge-on. Keep all feathers in order.
keys[4] = [
    [15, 18],
    [110, 36],
    [150, 69],
    [146, 56],
    [131, 43],
    [114, 34],
    [96, 25],
    [78, 18],
    [63, 10],
    [44, 2],
]
keys[5] = [
    [1, 59],
    [31, 84],
    [82, 124],
    [104, 107],
    [104, 89],
    [98, 74],
    [86, 59],
    [70, 44],
    [54, 32],
    [34, 19],
]
keys[8] = [
    [1, 23],
    [40, 69],
    [115, 87],
    [125, 77],
    [118, 61],
    [104, 50],
    [93, 38],
    [77, 28],
    [54, 13],
    [34, 2],
]
glider = np.array(
    [
        [19, -44],
        [82, -38],
        [147, -59],
        [154, -45],
        [143, -29],
        [129, -18],
        [109, -8],
        [89, -3],
        [70, 2],
        [48, 7],
    ],
    float,
)


def pose(phase, glide=0):
    f = phase / (2 * pi) * len(keys)
    i = int(np.floor(f))
    t = f - i
    a, b, d, e = [keys[(i + j) % len(keys)] for j in [-1, 0, 1, 2]]
    q = 0.5 * (
        2 * b
        + (d - a) * t
        + (2 * a - 5 * b + 4 * d - e) * t * t
        + (-a + 3 * b - 3 * d + e) * t * t * t
    )
    return q + (glider - q) * glide


def wing(c, phase, far=False, px=False, glide=0, fold=0):
    q = pose(phase, glide)
    if fold:
        rest = np.array(
            [
                [11, -15],
                [42, 4],
                [79, 34],
                [76, 35],
                [69, 36],
                [60, 35],
                [52, 32],
                [43, 28],
                [36, 24],
                [26, 19],
            ]
        )
        q += fold * (rest - q)
    if far:
        # A view just ahead of the bird, showing the opposite wing beyond its back.
        q[:, 0] = q[:, 0] * 0.65 - abs(q[:, 1]) * 0.47 - 12
        q[:, 1] *= 0.863
        if not px:
            q[:, 0] *= 0.82
        if q[2, 1] < -72:
            q[:, 1] *= 1.067
    edge = "0a0b1c" if px else "13121c"
    if px:
        main, side, hi = (
            ("1d202b", "0b1024", "373b43") if far else ("303744", "11141e", "748486")
        )
    else:
        main, side, hi = (
            ("262733", "191923", "494b53") if far else ("29273a", "191624", "545965")
        )
    # Reverse the overlap of the lower edge when the wrist rotates under.
    flip = min(1, max(0, (q[2, 1] - 9) / 39))
    low = 1 - 2 * flip
    w = 2.47 if px else 0.91
    shoulder = np.array([-13.0, 0.0])
    tips = q[2:]

    # Draw the scalloped underside with independent vanes on the trailing edge.
    def featherline(frac=1):
        j0 = shoulder
        p = tips * frac
        c.move_to(*j0)
        c.curve_to(*(q[0] * frac), *(q[1] * frac), *p[0])
        for j in range(7):
            a, b = p[j : j + 2]
            d = b - a
            depth = [0.225, 0.217, 0.187, 0.146, 0.109, 0.082, 0.064][j] * frac
            if frac != 1:
                depth *= 0.37
            root = (a + d * 0.55) * (1 - depth)
            c.curve_to(
                *(a + d * 0.284 - a * 0.01), *(a + d * 0.27 - a * depth * 0.69), *root
            )
            c.curve_to(*(root + d * 0.03), *(b - d * 0.216), *b)
        c.curve_to(*(p[-1] * 0.72 + [6, 6 * low]), 14, 22 * low, -7, 13 * low)
        c.curve_to(-14, 11 * low, -16, 5 * low, *j0)

    c.save()
    featherline()
    c.clip()
    c.set_source_rgb(*rgb(side))
    c.paint()
    for j in range(7):
        tip = tips[j]
        v = tips[j + 1] - tip
        b = tip + v * 0.19
        path(
            c,
            main,
            tip - v * 0.50,
            tuple(tip + v * 0.33),
            (*b, *(b * 0.69), *(tip * 0.44)),
            tuple(tip * 0.45 - v * 0.26),
            tuple(tip - v * 0.50),
        )
    featherline(0.61)
    paint(c, main, side, 1.15)
    c.move_to(-15, 10)
    c.curve_to(*q[0], *q[1], *q[2])
    paint(c, None, hi, 9 if px else 3.2)
    if not px:
        from paper import stroke, wash
        import random

        g = random.Random(99)
        for j in range(7):
            ex, ey = tips[j]
            for n in range(16):
                a = g.uniform(0.32, 0.82)
                b = g.uniform(0.83, 0.99)
                v = (tips[j + 1] - tips[j]) * g.uniform(-0.37, 0.41)
                stroke(
                    c,
                    ex * a + v[0],
                    ey * a + v[1],
                    ex * b + v[0],
                    ey * b + v[1],
                    0.57,
                    0.03,
                    "958ba2" if n % 3 == 0 else "090614",
                    0.29,
                    1,
                )
        for a in [0.51, 0.414, 0.318, 0.225, 0.146]:
            for j in range(10):
                n = j * 0.743
                h = int(n)
                f = n - h
                ex, ey = tips[h] * (1 - f) + tips[h + 1] * f
                c.save()
                c.translate(ex * a, ey * a)
                c.rotate(np.arctan2(ey, ex))
                d = g.uniform(0.88, 1.18)
                c.scale(d, 1)
                ellipse(c, 0, 0, 11.7, 6.77, "191525")
                wash(c, -1, -1, 12, 7, "3e3e56" if not far else "302d40", 0.84)
                for p in range(4):
                    dy = g.uniform(-5, 5)
                    stroke(c, -8, dy, 9, dy * 0.78, 0.34, 0.01, "77768a", 0.32, 1)
                c.restore()
    c.restore()
    featherline()
    paint(c, None, edge, w)

    # Join both shoulder contours to the torso, including edge-on exposures.
    if not far:
        if px:
            ellipse(c, 0, 2 * low, 13.6, 9.6, main)
        else:
            wash(c, 0, 1, 21, 16, main, 0.9)
