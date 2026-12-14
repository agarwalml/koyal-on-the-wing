"""Sprays of silk-tree florets painted with broken strokes and soft washes."""

import random as r, math as m, cv2, numpy as np, cairocffi as cc
from math import pi, sin, cos
from pinions import rgb, path, ellipse


from canvas import W, H, SCALE, px


def stroke(c, x, y, u, v, w, h, ink, alpha=1, bow=0):
    a = m.atan2(v - y, u - x)
    d = m.hypot(v - y, u - x)
    c.save()
    c.translate(x, y)
    c.rotate(a)
    c.move_to(0, -w)
    c.curve_to(0.37 * d, bow - w * 0.7, 0.74 * d, bow - h, d, -h)
    c.line_to(d, h)
    c.curve_to(0.72 * d, bow + h, 0.34 * d, bow + w * 0.73, 0, w)
    c.set_source_rgba(*rgb(ink), alpha)
    c.fill()
    c.restore()


def wash(c, x, y, w, h, color, opacity):
    c.save()
    c.translate(x, y)
    c.scale(w, h)
    g = cc.RadialGradient(0, 0, 0, 0, 0, 1)
    for t, a in [(0, 1), (0.54, 0.8), (0.81, 0.35), (1, 0)]:
        g.add_color_stop_rgba(t, *rgb(color), a * opacity)
    c.set_source(g)
    c.arc(0, 0, 1, 0, 2 * pi)
    c.fill()
    c.restore()


def grad(c, p, q, cols):
    g = cc.LinearGradient(*p, *q)
    for i, h in enumerate(cols):
        g.add_color_stop_rgb(i / (len(cols) - 1), *rgb(h))
    c.set_source(g)


def line(c, p, ink, w=0.8, alpha=1):
    c.move_to(*p[0])
    for pt in p[1:]:
        c.line_to(*pt)
    c.set_line_width(w)
    c.set_source_rgba(*rgb(ink), alpha)
    c.stroke()


def stick(c, x, y, u, v, d1, d2, bend):
    # Interleaved sumi strokes follow cambium, with burnt-umber drybrush detail.
    stroke(c, x, y, u, v, d1, d2, "362326", 1, bend)
    a = m.atan2(v - y, u - x)
    for i in range(int(2 * d1 + 3)):
        t = r.uniform(-1, 1)
        h = r.choice(["301d20", "604335", "8e6951", "20131c", "3c2923", "68442b"])
        if t < -0.68:
            h = "bd9070"
        stroke(
            c,
            x - sin(a) * d1 * t,
            y + cos(a) * d1 * t,
            u - sin(a) * d2 * t,
            v + cos(a) * d2 * t,
            r.uniform(0.23, 2),
            0.2,
            h,
            r.uniform(0.33, 0.84),
            bend + r.uniform(-2, 2),
        )


def branch(c, pts):
    for j, (p, q) in enumerate(zip(pts, pts[1:])):
        x, y, w = p
        u, v, z = q
        ellipse(c, x, y, w * 0.995, w * 0.995, "46302a")
        if w > 10 and j > 0:
            p0 = pts[j - 1]
            for h in range(-10, 11):
                a = 0.072 + 0.05 * sin(h * 34.7)
                stroke(
                    c,
                    x + a * (p0[0] - x),
                    y + a * (p0[1] - y) + w * h * 0.091,
                    x + a * (u - x),
                    y + a * (v - y) + w * h * 0.091,
                    1.85,
                    0.05,
                    "654534" if h % 2 else "492d26",
                    0.97,
                    2,
                )
        stick(
            c,
            x,
            y,
            u,
            v,
            w,
            z,
            (
                r.uniform(-0.072, 0.072) * m.hypot(u - x, v - y)
                if w < 10
                else r.uniform(-4, 4)
            ),
        )
        if z > 2:
            for k in range(4):
                d1 = (k - 1.7) * z * 0.4
                stroke(
                    c,
                    u - (u - x) * 0.18,
                    v - (v - y) * 0.18 + d1,
                    u + (u - x) * 0.024,
                    v + (v - y) * 0.024 + d1,
                    1.3,
                    0.08,
                    "725039",
                    0.52,
                    1,
                )
            ellipse(c, u, v, z * 0.8, z * 0.73, "483129")
            stroke(
                c,
                u - z * 0.6,
                v - z * 0.28,
                u + z * 0.5,
                v - z * 0.47,
                0.83,
                0.12,
                "d6bfa1",
                0.69,
                -z * 0.4,
            )
    # Short broken lines of light, knots and darker scales of bark.
    g = r.Random(pts[0][0] + len(pts))
    for p, q in zip(pts, pts[1:]):
        x, y, w = p
        u, v, z = q
        a = m.atan2(v - y, u - x)
        for j in range(int(16 * w)):
            t = g.random()
            d = g.uniform(-1, 1) * (w + t * (z - w))
            X = x + t * (u - x) - d * sin(a)
            Y = y + t * (v - y) + d * cos(a)
            length = g.uniform(3, 17)
            stroke(
                c,
                X,
                Y,
                X + cos(a) * length,
                Y + sin(a) * length,
                g.uniform(0.26, 1.56),
                0.07,
                g.choice(["301d1c", "21161a", "986a4c", "3d2a21", "c19567"]),
                g.uniform(0.19, 0.63),
                g.uniform(-1, 1.5),
            )
        if w >= 10:
            for j in range(16):
                a1 = a + g.uniform(-0.85, 0.85)
                t = g.random()
                X = x + t * (u - x)
                Y = y + t * (v - y)
                stroke(
                    c,
                    X,
                    Y,
                    X + w * 1.68 * cos(a1),
                    Y + w * 1.68 * sin(a1),
                    g.uniform(2.5, 4.21),
                    0.07,
                    "3e2a24",
                    0.57,
                    g.uniform(-3, 3),
                )


def leaf(c, x, y, a, L, w, tint=0):
    c.save()
    c.translate(x, y)
    c.rotate(a)
    palettes = [
        ["284d41", "416953", "789565", "a9b180"],
        ["4d5e41", "89915b", "b0aa73", "d3c693"],
        ["1f443b", "29694e", "64845b", "96ac70"],
        ["2b4d48", "577c60", "87a078", "c1c197"],
        ["5d6146", "9d9458", "c6af69", "ded094"],
    ]
    dark, mid, lite, pale = palettes[tint]
    bend = r.uniform(-0.23, 0.23)
    p = r.random() * 6
    d = r.uniform(-0.078, 0.078)

    def axis(t):
        return L * (bend * sin(pi * t) + d * sin(2 * pi * t)) * 0.77

    def edge(t, sign):
        return axis(t) + sign * w * (sin(pi * t) ** 0.87) * (
            0.96
            + 0.086 * sin(17 * pi * t + sign + p)
            + 0.042 * sin(27 * pi * t + p)
            + 0.18 * sign * sin(4 * t + p)
        )

    stroke(c, -4, 0, L * 0.18, axis(0.18), 1.68, 0.43, "57592e", 0.88, 1)
    for sign in (-1, 1):
        c.save()
        c.move_to(0, 0)
        for t in np.linspace(0.005, 1, 111):
            c.line_to(L * t, edge(t, sign))
        for t in np.linspace(1, 0, 51):
            c.line_to(L * t, axis(t) - sign * 0.44)
        c.close_path()
        c.clip()
        grad(
            c,
            (0, 0),
            (L, 0.3 * w),
            [mid, lite, mid, dark] if sign == -1 else [lite, mid, dark, mid],
        )
        c.paint()
        for i in range(95):
            t = r.uniform(0.07, 0.91)
            q = r.random()
            y = axis(t) * (1 - q) + edge(t, sign) * q
            wash(
                c,
                L * t,
                y,
                r.uniform(4, 21),
                r.uniform(3, 18),
                r.choice([pale, dark, mid]),
                r.uniform(0.048, 0.207),
            )
        for i in range(31):
            t = r.uniform(0.022, 0.85)
            k = t + r.uniform(0.069, 0.18)
            if k > 0.995:
                continue
            stroke(
                c,
                L * t,
                axis(t),
                L * k,
                edge(k, sign),
                r.uniform(0.24, 1.04),
                0.11,
                r.choice([pale, dark]),
                r.uniform(0.21, 0.49),
                sign * 1.63,
            )
        c.restore()
        line(
            c,
            [(t * L, edge(t, sign)) for t in np.linspace(0, 1, 101)],
            dark,
            0.78,
            0.78,
        )
    line(c, [(t * L, axis(t)) for t in np.linspace(0.02, 0.98, 64)], pale, 1.6, 0.78)
    c.restore()


def cluster(c, x, y, s, ang):
    c.save()
    c.translate(x, y)
    c.scale(s, s)
    c.rotate(ang)
    for j in range(6):
        a = 2 * pi * j / 6 + r.uniform(-0.31, 0.31)
        d = r.uniform(45, 69)
        u = cos(a) * d
        v = sin(a) * d
        stroke(c, 0, 0, u, v, 2.5, 1, "5d622f")
        c.save()
        c.translate(u, v)
        c.rotate(a)
        tone = r.choice(
            [
                ["30202a", "663536", "bc8170"],
                ["292131", "49323c", "846067"],
                ["4f5828", "949549", "d4c272"],
                ["6a652c", "acac5e", "dfd990"],
            ]
        )
        ellipse(c, 0, 0, 27, 17, tone[0], tone[0], 0.9)
        wash(c, -4, -2, 26, 19, tone[1], 0.97)
        wash(c, -11, -6, 11, 9, tone[2], 0.85)
        for k in range(39):
            X = r.uniform(-18, 19)
            Y = r.uniform(-10, 10)
            stroke(c, X, Y, X + 6, Y + 0.2, 0.57, 0.05, r.choice(tone), 0.46, 0.48)
        c.restore()
    ellipse(c, 0, 0, 6, 6, "76763d")
    ellipse(c, -2, 0, 3, 3, "c5b067")
    c.restore()


def bloom(c, x, y, s):
    c.save()
    c.translate(x, y)
    c.scale(s, s)
    c.rotate(r.uniform(-0.24, 0.24))
    for j in range(68):
        p = r.uniform(-1, 1)
        h = 78 - 30 * p * p + r.gauss(0, 9)
        stroke(c, 0, 0, 81 * p, -h, 1.27, 0.12, "796333", 0.61, -8 * p)
    for j in range(105):
        p = r.uniform(-1, 1)
        wash(
            c,
            p * 76,
            21 * p * p - 71 + r.gauss(0, 11),
            r.uniform(10, 32),
            r.uniform(9, 28),
            r.choice(["fff3bb", "f2c26c", "fffce0", "ffeab0"]),
            0.51,
        )
    for j in range(670):
        p = r.uniform(-1, 1)
        h = 74 - 21 * p * p + r.gauss(0, 12)
        stroke(
            c,
            p * 74,
            -h,
            p * 79,
            -h - 9 * r.random(),
            r.uniform(0.42, 1.81),
            0.05,
            r.choice(["fff9e6", "fff8cd", "ffefba", "df9c37"]),
            0.70,
        )
    c.restore()


def perchplate(c):
    # Trunk centre line at the feet is y = 566 + .309 (x-800).
    branch(
        c,
        [
            (1690, 818, 26),
            (1481, 802, 24),
            (1336, 746, 21),
            (1217, 701, 24),
            (1101, 662, 23),
            (930, 606, 22),
            (716, 540, 17),
            (589, 478, 14),
            (407, 420, 10),
            (221, 295, 5),
            (96, 220, 0.5),
        ],
    )
    branch(
        c,
        [(589, 477, 10), (427, 528, 8), (349, 516, 5), (180, 565, 3), (110, 612, 0.3)],
    )
    branch(c, [(345, 518, 5), (297, 452, 3), (244, 431, 1)])
    branch(c, [(408, 419, 9), (359, 286, 5), (265, 184, 3), (277, 146, 0.3)])
    branch(c, [(356, 286, 3), (398, 203, 2), (482, 154, 0.3)])
    branch(
        c,
        [
            (1336, 746, 14),
            (1357, 632, 12),
            (1332, 505, 9),
            (1382, 350, 5),
            (1311, 180, 2),
            (1318, 105, 0.4),
        ],
    )
    branch(c, [(1356, 625, 7), (1485, 560, 5), (1618, 570, 2)])
    branch(c, [(1344, 470, 5), (1256, 405, 3), (1085, 363, 0.4)])
    branch(c, [(1378, 354, 5), (1440, 262, 3), (1526, 204, 0.4)])
    for args in [
        (265, 176, -2.27, 213, 33, 1),
        (263, 180, -1.43, 199, 29, 0),
        (358, 278, -1.62, 216, 29, 2),
        (353, 266, -2.48, 201, 31, 0),
        (407, 198, -0.87, 180, 22, 3),
        (417, 194, -0.39, 139, 16, 2),
        (220, 292, -2.92, 235, 28, 1),
        (226, 295, 2.78, 189, 27, 0),
        (244, 435, -2.97, 168, 24, 2),
        (180, 566, 2.21, 210, 33, 3),
        (184, 566, 1.58, 193, 24, 1),
        (426, 528, 2.19, 232, 25, 0),
        (427, 528, 1.37, 205, 28, 3),
        (350, 518, 1.97, 156, 22, 1),
        (1312, 180, -2.43, 292, 36, 3),
        (1315, 173, -1.87, 174, 21, 1),
        (1390, 338, -1.39, 259, 33, 0),
        (1382, 346, -0.59, 208, 28, 2),
        (1265, 411, -2.33, 260, 35, 0),
        (1255, 407, -2.97, 242, 27, 2),
        (1334, 492, -0.39, 202, 26, 0),
        (1485, 558, -0.95, 177, 27, 3),
        (1358, 631, 0.48, 266, 36, 2),
        (1354, 633, 1.08, 180, 21, 0),
    ]:
        leaf(c, *args)
    cluster(c, 252, 433, 0.88, 0.66)
    cluster(c, 340, 541, 0.82, 1.9)
    cluster(c, 1482, 552, 0.97, 2)
    cluster(c, 1451, 276, 0.74, 1)
    cluster(c, 1087, 365, 0.85, 3)
    bloom(c, 277, 146, 0.94)
    bloom(c, 1250, 400, 0.69)


def canopy(c):
    # Spaced foliage around the outer field of the page.
    for j in range(7):
        x = 90 + j * 727
        c.save()
        c.translate(x, 1010 + r.uniform(-30, 78))
        c.scale(r.choice([-1, 1]), 1)
        branch(
            c,
            [
                (0, 0, 15),
                (41, -153, 11),
                (168, -210, 7),
                (237, -298, 4),
                (357, -349, 1),
            ],
        )
        branch(c, [(44, -155, 8), (-78, -282, 4), (-97, -386, 1)])
        branch(c, [(160, -214, 5), (285, -218, 3), (395, -201, 0.3)])
        for X, Y in [(236, -298), (298, -218), (-78, -283), (45, -160)]:
            a = r.uniform(-2.79, -0.3)
            for i in range(3):
                leaf(
                    c,
                    X,
                    Y,
                    a + 0.68 * i,
                    r.uniform(125, 239),
                    r.uniform(18, 32),
                    r.choice([0, 1, 2, 3]),
                )
        cluster(c, -75, -270, 0.78, 2.2)
        bloom(c, -99, -386, 0.98)
        bloom(c, 355, -344, 0.77)
        c.restore()
        c.save()
        c.translate(x + 337, -148 - 58 * sin(j * 13.9))
        c.scale(1 if j % 2 else -0.77, 1 if j % 3 else 1.3)
        branch(c, [(-286, -21, 10), (-42, 88, 6), (123, 136, 3), (336, 152, 0.7)])
        for X, Y in [(-54, 85), (87, 125), (282, 146)]:
            for i in range(3):
                leaf(
                    c,
                    X,
                    Y,
                    r.uniform(0.13, 0.56) + i * 0.54,
                    r.uniform(80, 190),
                    r.uniform(13, 27),
                    r.choice([0, 2, 3, 4]),
                )
        cluster(c, 129, 140, 0.72, 0) if j % 2 else bloom(c, 129, 140, 0.67)
        c.restore()


def render():
    r.seed(7482)
    for name, width in [("bough", 2048), ("herb", 5200)]:
        surface = cc.ImageSurface(cc.FORMAT_ARGB32, px(width), px(1220))
        c = cc.Context(surface)
        c.scale(SCALE, SCALE)
        c.set_line_join(cc.LINE_JOIN_ROUND)
        c.set_line_cap(cc.LINE_CAP_ROUND)
        c.translate(224 if name == "bough" else 0, 160)
        (perchplate if name == "bough" else canopy)(c)
        surface.flush()
        np.save(
            name + ".npy",
            np.frombuffer(surface.get_data(), np.uint8).reshape(px(1220), px(width), 4),
        )
    # Fine bast fibres suspended in the sheet, ink droplets and mineral inclusions
    s = cc.ImageSurface(cc.FORMAT_ARGB32, W, H)
    c = cc.Context(s)
    c.scale(SCALE, SCALE)
    for j in range(59000):
        x = r.uniform(-22, 1622)
        y = r.uniform(-20, 920)
        a = r.gauss(0, 1.02)
        l = r.expovariate(1 / 7) + 1
        stroke(
            c,
            x,
            y,
            x + l * cos(a),
            y + l * sin(a),
            r.uniform(0.13, 1.49),
            0.05,
            r.choice(["fffef6", "fffcec", "613826", "94632a"]),
            r.uniform(0.08, 0.49),
            r.gauss(0, 1.54),
        )
    for j in range(2300):
        x = r.random() * 1600
        y = r.random() * 900
        wash(
            c,
            x,
            y,
            r.uniform(0.6, 3.7),
            r.uniform(0.8, 2.2),
            r.choice(["603614", "fffbdf"]),
            r.uniform(0.16, 0.65),
        )
    s.flush()
    np.save("fibres.npy", np.frombuffer(s.get_data(), np.uint8).reshape(H, W, 4))


if __name__ == "__main__":
    render()
