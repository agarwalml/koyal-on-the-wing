"""A 320 x 180 cutout stage. One cell is twelve output pixels across at UHD."""

import numpy as np, cv2, math, random
from math import sin, cos, pi
from functools import lru_cache
from timeline import smooth, curve, peak


@lru_cache(None)
def col(s):
    return tuple(bytes.fromhex(s)[::-1])


def points(p):
    return np.rint(p).astype(np.int32)


def line(im, p, h, w=1):
    cv2.polylines(im, [points(p)], False, col(h), w)


def poly(im, p, h, ink=None):
    cv2.fillPoly(im, [points(p)], col(h))
    if ink:
        cv2.polylines(im, [points(p)], True, col(ink))


def ball(im, x, y, w, h, c):
    cv2.ellipse(im, (round(x), round(y)), (round(w), round(h)), 0, 0, 360, col(c), -1)


def box(im, x, y, w, h, c):
    cv2.rectangle(
        im, (round(x), round(y)), (round(x + w - 1), round(y + h - 1)), col(c), -1
    )


def blit(im, art, x, y):
    x, y = round(x), round(y)
    dx = max(0, x)
    dy = max(0, y)
    w = min(im.shape[1], x + art.shape[1]) - dx
    h = min(im.shape[0], y + art.shape[0]) - dy
    if w <= 0 or h <= 0:
        return
    a = art[dy - y : dy - y + h, dx - x : dx - x + w]
    m = a[:, :, 3] > 0
    im[dy : dy + h, dx : dx + w][m] = a[m, :3]


def cross(im, x, y, r, c):
    line(im, [(x - r, y), (x + r, y)], c)
    line(im, [(x, y - r), (x, y + r)], c)
    if r > 2:
        box(im, x - 1, y - 1, 3, 3, c)


W, H = 320, 180
# Read the original sprite on its four-pixel grid.
sprite = cv2.imread("koyal.png", -1)[::4, ::4][45:, 25:104].copy()
sky = np.zeros((180, 320, 3), "uint8")
sky[:] = col("4872bb")
Y, X = np.indices((180, 320))
for i, h in enumerate(
    [
        "4872bb",
        "5590d4",
        "63b1e1",
        "77c8e8",
        "8adce9",
        "a6e6e8",
        "cbf1de",
        "fdf2c5",
        "ffe4ac",
    ]
):
    sky[Y >= i * 13 + np.array([[-3, 1], [3, -1]])[Y % 2, X % 2]] = col(h)
for i, h in enumerate(["b9ebdf", "e0f1cf", "fff4c1", "fffdda"]):
    ball(sky, 72, 46, [32, 26, 23, 20][i], [32, 26, 23, 20][i], h)


def cloud(im, x, y, s, r):
    lumps = [
        (
            x + j * s * 0.39,
            y - r.random() * s * 0.39,
            r.uniform(0.4, 0.87) * s * (1 - abs(j) * 0.133),
        )
        for j in range(-5, 6)
    ]
    for d, h in [(4, "98c4e4"), (2, "dae5eb"), (0, "fff7de")]:
        for a, b, R in lumps:
            ball(im, a, b + d * min(s / 12, 1), 1.4 * R, R, h)
        line(im, [(x - 2.5 * s, y + d), (x + 2.5 * s, y + d)], h)
    for j in range(3):
        q = x + r.randint(-28, 28)
        box(im, q, y + int(s * 0.67) + j * 2, 1 + r.randrange(11), 1, "fff9ce")


def florets(im, x, y, r):
    for j in range(22):
        dx = r.randrange(-13, 14)
        dy = r.randrange(-4, 6)
        line(im, [(x + dx, y + dy), (x + dx + 1, y + dy - 4)], "58ad52")
        if not j % 3:
            cross(
                im,
                x + dx + 1,
                y + dy - 4,
                1,
                r.choice(["fff9dc", "ffb7bb", "ff7771", "ffde66"]),
            )
            box(im, x + dx + 1, y + dy - 4, 1, 1, "ffb53e")


def bush(im, x, y, s, r, palette):
    for i in range(6):
        u, v = x + r.randint(-s, s), y + r.randint(-s // 2, s // 2)
        d = r.randint(s // 2, s)
        ball(im, u, v, d, d, palette[0])
        ball(im, u - 1, v - 2, d - 1, d - 1, palette[1])
        for j in range(5):
            a = r.random() * 3 + 0.4
            ball(im, u + cos(a) * d * 0.72, v - sin(a) * d * 0.79, 2, 2, palette[2])


@lru_cache(None)
def scenery(idx):
    r = random.Random(67 + idx)
    im = np.zeros((180, 800, 3), "uint8")
    if idx == 0:
        for j in range(14):
            cloud(im, j * 63 + 1, r.randint(13, 88), r.randint(5, 16), r)
    elif idx in (1, 2):
        shades = [
            ["a1bbdd", "97aacc", "7f94c8", "c1d7e4"],
            ["799fc2", "5984a7", "477397", "96bad2"],
        ][idx - 1]
        for i in range(-1, 15):
            x = 63 * i + r.randrange(34)
            y = r.randint(64, 108) + 21 * (idx - 1)
            h = r.randint(6, 21)
            poly(
                im,
                [
                    (x - 52, 151),
                    (x - h, y + 5),
                    (x - h * 0.58, y),
                    (x + h * 0.56, y),
                    (x + h, y + 7),
                    (x + 52, 151),
                ],
                shades[0],
            )
            poly(
                im,
                [
                    (x, y + 5),
                    (x + h * 0.56, y),
                    (x + h, y + 7),
                    (x + 52, 151),
                    (x - 5, 151),
                ],
                shades[1],
            )
            for j in range(9):
                u = r.randint(-h, h)
                box(
                    im,
                    x + u,
                    y + 6 + r.randint(2, 22),
                    r.randint(1, 4),
                    r.randint(6, 19),
                    r.choice(shades[1:]),
                )
            if idx == 2 and i % 2:
                box(im, x - 4, y + 2, 7, 42, "bceef1")
                box(im, x - 3, y + 7, 2, 35, "effff6")
                box(im, x + 3, y + 13, 2, 31, "83dceb")
            for j in range(6):
                u = x + r.randint(-h, h)
                v = y + r.randrange(6)
                ball(
                    im,
                    u,
                    v,
                    r.randint(3, 9),
                    r.randint(3, 7),
                    "6d9cb6" if idx == 1 else "418c90",
                )
                ball(
                    im,
                    u,
                    v - 3,
                    r.randint(3, 7),
                    r.randint(2, 4),
                    "a7cee0" if idx == 1 else "7dc8a5",
                )
        if idx == 2:
            box(im, 0, 136, 800, 45, "4ca5b5")
            box(im, 0, 137, 800, 4, "96ebdf")
            box(im, 0, 141, 800, 12, "6cced5")
            for j in range(390):
                box(
                    im,
                    r.randrange(800),
                    r.randint(137, 163),
                    r.randint(2, 14),
                    1,
                    r.choice(["acebdb", "9be3cf", "edffd2"]),
                )
    elif idx == 3:
        box(im, 0, 167, 800, 20, "195964")
        for x in range(0, 820, 10):
            y = int(163 + 9 * cos(x / 30) + 7 * sin(x / 61))
            bush(im, x, y, r.randint(6, 11), r, ["195260", "2c8e72", "80c854"])
            if r.random() < 0.36:
                florets(im, x, y - 7, r)
    else:
        for x in range(0, 841, 142):
            for j in range(6):
                y = 185 + r.randint(-6, 9)
                bush(
                    im,
                    x + j * 12,
                    y,
                    r.randint(8, 17),
                    r,
                    ["14374d", "1f5e60", "21816e"],
                )
            for j in range(12):
                u = x + r.randint(0, 70)
                v = r.randrange(156, 180)
                line(im, [(u, v), (u + 3, 180)], "4c9a5f")
                cross(im, u, v, 2, r.choice(["ed7664", "ffbb58", "fff69e"]))
                box(im, u, v, 1, 1, "ffe198")
            if x % 284 == 0:
                for j in range(4):
                    bush(
                        im,
                        x + j * 10,
                        1,
                        r.randint(6, 15),
                        r,
                        ["193850", "1d645e", "61a85f"],
                    )
    return np.dstack((im, (im[:, :, 1] > 0).astype("uint8") * 255))


def perchbranch(im, x, y):
    p = np.array(
        [[0, 6], [29, 3], [53, 0], [104, 1], [157, 9], [208, 14], [252, 13], [307, 8]]
    ) + [x, y]
    line(im, p, "311d39", 9)
    line(im, p, "80424b", 7)
    line(im, p - [0, 2], "cc7747", 3)
    line(im, p - [0, 3], "f3b652")
    for i in [4, 5, 6]:
        a, b = p[i]
        line(im, [(a, b), (a + 22, b - 29), (a + 27, b - 32)], "48263c", 2)
        for s in [-1, 1]:
            for j in range(3):
                u = a + 8 + 6 * j
                v = b - 10 - 8 * j
                poly(
                    im,
                    [
                        (u, v),
                        (u + 3 * s, v - 9),
                        (u + 12 * s, v - 14),
                        (u + 10 * s, v - 6),
                    ],
                    "91cc53" if j % 2 else "329869",
                    "153b4c",
                )
                line(im, [(u, v), (u + 9 * s, v - 10)], "effb8f")
        cross(im, a + 25, b - 32, 3, "ff747d")
        box(im, a + 24, b - 33, 3, 3, "ffe487")
    for j in range(3):
        poly(
            im,
            [
                (x + 38, y + 2),
                (x + 34 - j * 9, y + 1),
                (x + 23 - j * 11, y + 12 + j * 2),
                (x + 37 - j * 9, y + 10),
            ],
            "68a950",
            "163b4a",
        )


from pinions import cc, wing as contour, ellipse, path


def wing(im, x, y, phase, side, fold=0, glide=0):
    buf = np.zeros((180, 320, 4), np.uint8)
    surface = cc.ImageSurface.create_for_data(buf, cc.FORMAT_ARGB32, 320, 180)
    c = cc.Context(surface)
    c.set_antialias(cc.ANTIALIAS_NONE)
    c.set_line_join(cc.LINE_JOIN_ROUND)
    c.set_line_cap(cc.LINE_CAP_ROUND)
    c.translate(round(x), round(y))
    c.scale(0.447, 0.421)
    contour(c, phase, side == 1, True, glide, fold)
    surface.flush()
    blit(im, buf, 0, 0)


def flyer(im, x, y, t, pitch, fold):
    phase = 2 * pi * (t * 1.876 + 0.05 * sin(3.1 * t)) + 0.067
    g = smooth(0.81, 1.18, t) * (1 - smooth(1.53, 1.94, t)) + smooth(6.48, 6.83, t) * (
        1 - smooth(7.23, 7.6, t)
    )
    # Raised shoulders and a fanned, steering tail as the feet reach for the perch.
    x, y = round(x), round(y)
    ox = x + 23
    oy = y + 14
    b = np.array([x + 47 - 6 * fold, y + 18 + 15 * fold + pitch * 0.35])
    a = np.array([ox, oy])
    wing(im, *b, phase, 1, fold, g)
    dark = "020513"
    deep = "111937"
    dx = 121 - 37 * fold
    dy = 29 + pitch * 2 + 51 * fold - 2.4 * sin(phase - 0.48)
    base = np.array([x + 57, y + 25 + 19 * fold + pitch])
    for j in [-1, 0, 1]:
        tip = np.array(
            [x + dx - abs(j) * 7 - j * fold * 5, y + dy + 4 * j + 2 * abs(j)]
        )
        poly(
            im,
            [
                base - [0, 4],
                tip + [-5, -5],
                tip + [0, -3],
                tip,
                tip + [-2, 2],
                base + [0, 4],
            ],
            "181c24" if j != 0 else "232730",
            dark,
        )
        line(im, [base, tip - [4, 3]], "363e45")
    if fold > 0.35:
        for j in (-6, 6):
            x0, y0 = b + [j, 12]
            x1, y1 = x0 - 7, y0 + 30 * fold
            line(im, [(x0, y0), (x1, y1), (x1 - 6, y1 + 3)], dark, 2)
            line(im, [(x1, y1), (x1 + 3, y1 + 4)], dark)
            line(im, [(x1 + 1, y1 - 5), (x1, y1), (x1 - 3, y1 + 1)], "526073")
    buf = np.zeros((180, 320, 4), np.uint8)
    surf = cc.ImageSurface.create_for_data(buf, cc.FORMAT_ARGB32, 320, 180)
    c = cc.Context(surf)
    c.set_antialias(cc.ANTIALIAS_NONE)
    c.translate(x, y)
    path(
        c,
        dark,
        (12, 16),
        (18, 6, 33, 5, 39, 12 + fold * 6),
        (
            51,
            6 + fold * 20,
            68,
            9 + pitch + fold * 22,
            84 - 15 * fold,
            23 + pitch + 35 * fold,
        ),
        (
            64 - 6 * fold,
            33 + pitch + 35 * fold,
            38 - 11 * fold,
            43 + 27 * fold,
            20 - 4 * fold,
            24 + 18 * fold,
        ),
        (17, 22 + 13 * fold, 11, 17, 12, 16),
        ink="02020a",
        r=1.5,
    )
    path(
        c,
        "596876",
        (18, 21 + 11 * fold),
        (26, 25 + 11 * fold),
        (32, 22 + 10 * fold),
        (37, 26 + 10 * fold),
        (33, 30 + 16 * fold),
        (25, 29 + 16 * fold),
        (18, 21 + 11 * fold),
    )
    surf.flush()
    blit(im, buf, 0, 0)
    blit(im, sprite[:22, :40], x, y)
    wing(im, *b, phase, -1, fold, g)


def flutter(im, x, y, t):
    r = abs(sin(t * pi * 3.8))
    w = round(3 + r * 6)
    for s in [-1, 1]:
        for j in range(2):
            u = x + s * w * (0.65 - 0.26 * j)
            v = y - 2 + j * 5
            ball(im, u, v, max(1, w * (0.63 - j * 0.12)), 4 - j, "3e2038")
            ball(im, u, v, max(1, w * (0.51 - j * 0.12)), 3 - j, "fa7b2a")
            box(im, u, v - 1, 2, 2, "ffed78")
    line(im, [(x, y - 2), (x, y + 4)], "351435", 1)
    line(im, [(x - 2, y - 5), (x, y - 3), (x + 2, y - 5)], "351435")


def pixel(n, target=None):
    t = n / 24

    def C(*keys):
        return curve(t, *keys)

    im = sky.copy()
    travel = min(t, 2.93) + max(0, t - 5.23)
    for i in range(4):
        sh = round((travel * [7, 21, 51, 97][i] + t * [3, 0, 0, 0][i]) % 800)
        for j in [-800, 0]:
            blit(im, scenery(i), sh + j, 0)
    for k in range(18):
        u = (k * 67 + 49 * travel + 12 * t) % 320
        v = 144 + 5 * sin(k * 7.33)
        if cos(k * 38 + t * 5.4) > 0.66:
            cross(im, u, v, 1, "fffed9")
    perchx = C((0, -490), (2.07, -307), (2.97, 118), (5.19, 118), (6.24, 456))
    py = C((0, 202), (2, 197), (3, 127), (5.15, 127), (6.27, 223))
    if -297 < perchx < 322:
        perchbranch(im, perchx, py)
    tt = n / 24
    if 2.87 <= t < 5.334:
        px = 135
        py = 49 - round(5 * peak(t, 2.83, 0.085) + 12 * peak(t, 5.373, 0.099))
        # Separate the face at the neck seam to follow the approaching butterfly.
        tail = np.array(
            [
                [px + 58, py + 60],
                [px + 83, py + 86],
                [px + 99, py + 97],
                [px + 96, py + 101],
                [px + 70, py + 83],
            ]
        )
        poly(im, tail, "182b3d", "040515")
        blit(im, sprite[21:], px, py + 21)
        step = round(peak(t, 4.21, 0.53) * 3) - round(peak(t, 3.42, 0.23))
        pose = sprite[:25].copy()
        if 3.39 < t < 3.49 or 4.51 < t < 4.61:
            pose[9:16, 20:29] = [0, 0, 0, 255]
            pose[13, 21:28] = [68, 55, 42, 255]
        blit(im, pose, px - step, py + round(sin(t * 5) * 1.3))
        if 2.87 <= t < 2.931 or 5.273 <= t < 5.334:
            wing(im, px + 42, py + 34, tt * pi * 3.752 + 0.067, -1, 0.914)
        if 3.57 <= t < 4.37:
            z = smooth(3.57, 4.37, t)
            cross(im, px + 48, py - 7 - z * 10, round(3 * sin(z * pi)), "fffeca")
    else:
        x = C(
            (0, 100),
            (1.19, 125),
            (2.24, 110),
            (2.99, 134),
            (5.2, 134),
            (5.76, 78),
            (6.85, 122),
            (8, 104),
        )
        y = C(
            (0, 67),
            (1.22, 64),
            (2.18, 73),
            (2.82, 50),
            (3, 51),
            (5.15, 49),
            (5.95, 67),
            (6.96, 61),
            (8, 64),
        )
        fold = smooth(2.61, 2.91, t) * (1 - smooth(5.26, 5.63, t))
        y -= 4 * peak(t, 5.346, 0.132)
        flyer(
            im,
            round(x),
            round(y + 2.4 * cos(11.79 * tt - 0.54)),
            tt,
            round(4 * sin(t * 3) + 3 * fold),
            fold,
        )
    bx = C(
        (0, 82),
        (1, 49),
        (2, 91),
        (3, 64),
        (4.34, 116),
        (5.48, 48),
        (6.5, 69),
        (7.04, 42),
        (7.57, 87),
        (8, 82),
    )
    by = C(
        (0, 75),
        (1, 41),
        (2, 100),
        (3.13, 44),
        (4.44, 67),
        (5.2, 29),
        (6, 71),
        (7, 48),
        (7.57, 82),
        (8, 75),
    ) + 3 * sin(t * 9)
    if target is not None:
        q = max(smooth(7.14, 7.54, t), 1 - smooth(0.31, 0.64, t))
        bx += q * (target[0] / 5 - bx)
        by += q * (target[1] / 5 - by)
    for j in range(6):
        sz = round(1.2 + 1.12 * sin(t * 10 + j * 13.72))
        if (
            sz
            and (not 2.9 < t < 5.4 or bx + 15 + j * 6 < 133)
            and (abs(by - y) > 32 if not 2.87 <= t < 5.334 else True)
        ):
            cross(im, bx + 13 + j * 6, by + 8 * sin(j + t * 4), sz, "fffecb")
    flutter(im, bx, by, tt)
    shift = round((travel * 155 + 97) % 800)
    for j in [-800, 0]:
        blit(im, scenery(4), shift + j, 0)
    return im


if __name__ == "__main__":
    sheet = np.vstack(
        [
            np.hstack([pixel(i) for i in row])
            for row in [
                [0, 17, 35],
                [51, 67, 74],
                [87, 102, 116],
                [126, 144, 164],
                [177, 185, 192],
            ]
        ]
    )
    cv2.imwrite("spriteboard.png", sheet.repeat(2, 0).repeat(2, 1))
