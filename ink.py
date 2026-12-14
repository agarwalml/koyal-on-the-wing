"""Koyal, an animated natural history plate. Draw each pose with feather-sized brush marks."""

from paper import cc, stroke, wash, grad, ellipse, branch, path, line, rgb
from pinions import pose
from math import pi, cos, sin, atan2, hypot
from timeline import curve, peak, smooth, wood
import cv2, random, numpy as np, sys


from canvas import W, H, SCALE, px


def fade(a, b, f):
    return a + (b - a) * f


def rotate(x, y, r):
    return x * cos(r) - y * sin(r), x * sin(r) + y * cos(r)


def quill(c, x, y, x1, y1, w, bend, idx, kind=0, far=False):
    # Asymmetric vanes with a shaft, barbs, and a brushed crescent at the rounded tip.
    c.save()
    c.translate(x, y)
    c.rotate(atan2(y1 - y, x1 - x))
    le = hypot(x1 - x, y1 - y)
    c.move_to(0, 0)
    c.curve_to(
        le * 0.18,
        bend - w * 0.79,
        le * 0.48,
        bend - w,
        le * (0.974 if kind == 2 else 0.88),
        -w * 0.84,
    )
    c.curve_to(
        le * 1.012,
        -w * 0.47,
        le * 1.006,
        w * 0.65,
        le * (0.966 if kind == 2 else 0.90),
        w * 0.86,
    )
    c.curve_to(le * 0.41, bend + w * 1.21, le * 0.21, bend + w * 0.87, 0, 0)
    pal = [
        ["10111b", "20212c", "2c2e3b", "17151e"],
        ["161824", "242736", "343747", "1b1926"],
        ["13121e", "272839", "303343", "1c1a29"],
        ["13131c", "1f2330", "302e3b", "171724"],
    ][idx % 4]
    if far:
        pal = ["17161c", "1e1f29", "262431", "14131b"]
    if kind == 2:
        pal = ["14141b", "26262c", "23242e", "161720"]
    grad(c, (le * 0.12, -w), (le * 0.16, w), pal)
    c.fill_preserve()
    c.set_line_width(0.31 if not kind else 0.42)
    c.set_source_rgba(0.04, 0.025, 0.07, 0.72)
    c.stroke_preserve()
    c.clip()
    g = random.Random(idx * 23 + 56)
    if kind != 0:
        for j in range(40):
            t = g.uniform(-0.9, 0.98)
            f = g.uniform(0.07, 0.83)
            stroke(
                c,
                le * f,
                bend * (1 - f) + w * t,
                le * (f + 0.45),
                w * t,
                0.18,
                0.03,
                "837e7d" if j % 3 == 0 else "100c17",
                0.29,
                bend * 0.23,
            )
        stroke(
            c,
            le * 0.09,
            bend * 0.24,
            le * 0.978,
            0.12 * w,
            0.29,
            0.02,
            "96999f",
            0.49,
            bend * 0.94,
        )
        stroke(
            c,
            le * 0.09,
            bend * 0.24 + 0.27,
            le * 0.978,
            0.12 * w + 0.28,
            0.32,
            0.03,
            "0e0a12",
            0.72,
            bend,
        )
    else:
        wash(
            c,
            le * 0.75,
            -0.07 * w,
            min(le * 0.51, 13.8),
            w * 1.08,
            "48475e" if idx % 2 else "44445a",
            0.92 if not far else 0.49,
        )
        for j in range(9):
            off = g.uniform(-w * 0.69, w * 0.64)
            stroke(
                c,
                le * 0.48,
                off * 0.4,
                le,
                off,
                0.19,
                0.04,
                "8d9398" if j % 3 == 1 else "171322",
                0.34,
                0.56,
            )
    c.move_to(le * (0.948 if kind == 2 else 0.82), -0.67 * w)
    c.curve_to(
        le * 1.005,
        -w * 0.42,
        le * 0.996,
        w * 0.55,
        le * (0.96 if kind == 2 else 0.86),
        w * 0.78,
    )
    c.set_line_width(0.32 if kind == 0 else 0.52)
    c.set_source_rgba(0.65, 0.71, 0.81, 0.42 if (idx % 3 == 0 or kind) else 0.25)
    c.stroke()
    c.restore()


def pinion(c, ph, gl, fold, far):
    q = pose(ph, gl)
    q[:, 0] = q[:, 0] * 0.925 + np.abs(q[:, 1]) * 0.10
    q[:, 1] *= 0.87
    if far:
        q[:, 0] = q[:, 0] * 0.73 - abs(q[:, 1]) * 0.38
        q[:, 1] *= 0.86
    q[:, 0] -= 19
    q[:, 1] -= 7
    rest = np.array(
        [
            [-25, -29],
            [27, -28],
            [119, 5],
            [112, 8],
            [102, 9],
            [88, 11],
            [77, 13],
            [66, 14],
            [56, 16],
            [45, 16],
        ],
        float,
    )
    q = fade(q, rest, fold)
    q[:, 1] -= fold * 4.5
    if far:
        q[:, 1] -= fold * 1.2
        q[:, 0] -= fold * 8
    base = np.array([-35.0, -7])
    span = q[2:]
    front = span[0]
    normal = np.array([-front[1] - 7, front[0] + 35])
    normal /= np.linalg.norm(normal)
    rev = 1 - 2 * smooth(-2, 43, front[1])

    def area(t, s):
        # leading edge and the scalloped trailing margin on the moving wing
        A = (
            (1 - t) ** 3 * base
            + 3 * t * (1 - t) ** 2 * q[0]
            + 3 * t * t * (1 - t) * q[1]
            + t**3 * front
        )
        e = np.array([9.0, 16.0 * rev])
        f = (1 - t) ** 2 * base + 2 * t * (1 - t) * e + t * t * span[-1]
        f += np.array([0, 9 * fold * sin(pi * t)])
        return fade(A, f, s)

    c.save()
    c.move_to(*base)
    c.curve_to(*q[0], *q[1], *front)
    for i, b in enumerate(span[1:]):
        a = span[i]
        d = (a + b) * 0.5
        interior = fade(d, base, (1 - fold) * (0.221 - 0.022 * i))
        c.line_to(*interior)
        c.line_to(*b)
    c.curve_to(9, 23 * rev, -41, 20 * rev, *base)
    c.set_source_rgb(*rgb("181923"))
    c.fill()
    for i in range(7, -1, -1):
        a = area(0.38, 0.14 + 0.82 * i / 7)
        b = span[i]
        w = fade(7.92 if i < 4 else 9.0, 5.09, fold)
        quill(c, *a, *b, w, rev * (-5.3 + i * 0.28), i, 1, far)
    # Rows of smaller feathers on the mantle.
    for j in range(5):
        for i in range(8, -1, -1):
            u = i / 8
            a = area(0.12 + j * 0.011, 0.12 + 0.78 * u)
            b = fade(span[min(7, i)], span[max(0, i - 1)], u)
            tip = fade(a, b, (0.634 - 0.099 * j))
            tip += normal * (u - 0.5) * fade(19, 23, fold) * rev
            tip[1] += fold * (u - 0.51) * 3
            quill(
                c,
                *a,
                *tip,
                fade(8.5, 7.36, fold) - j * 0.51,
                -1.48 * rev,
                i + 7 * j,
                0,
                far
            )
    wash(c, -20, -5, 22, 17, "232331", 0.83)
    c.restore()


def tor(c, t, hx, hy, a, look):
    # Crown, chin, throat and keel share one continuous silhouette.
    g = random.Random(971)

    def H(x, y):
        u, v = rotate(x, y, a)
        return u + hx, v + hy

    c.save()
    c.move_to(*H(-21, -5))
    c.curve_to(*H(-17, -16), *H(-6, -20), *H(5, -18.5))
    c.curve_to(*H(24, -17.5), -49, -25, -26, -27)
    c.curve_to(24, -31, 55, -6, 84, 1)
    c.line_to(76, 9)
    c.curve_to(41, 10, 30, 31, -6, 32)
    # A single sweep from keel to mandible, independent of the turn of the face.
    reach = smooth(-22, 12, hy)
    chin = H(-18, 2)
    c.curve_to(-51, 33, chin[0] + 30 + 2 * reach, chin[1] + 18 - 16 * reach, *chin)
    c.curve_to(*H(-19, 0), *H(-20, -2), *H(-21, -5))
    grad(c, (0, -37), (0, 32), ["17141d", "22222c", "282938", "14131d"])
    c.fill_preserve()
    c.set_line_width(0.59)
    c.set_source_rgb(*rgb("14121b"))
    c.stroke_preserve()
    c.clip()
    wash(c, -42, 4, 39, 25, "324352", 0.61)
    wash(c, hx, hy, 46, 22, "0e0c17", 0.85)
    wash(c, -46, -15, 39, 9, "515678", 0.28)
    # Fine directional hatching follows the feather tracts.
    for j in range(1180):
        x = g.uniform(-90, 71)
        y = g.uniform(-34, 32)
        u = min(1, max(0, (-x - 23) / 40))
        dy = 1.0 - x * 0.083 - 1.8 * sin(y * 0.21)
        stroke(
            c,
            x,
            y,
            x + g.uniform(5, 14),
            y + dy + g.uniform(-2, 2),
            g.uniform(0.09, 0.39),
            0.01,
            g.choice(["07070e", "15111e", "868c96", "101118", "515a6b"]),
            g.uniform(0.12, 0.39),
            1.0,
        )
    for i in range(4):
        for j in range(6):
            x = -50 + i * 6 + j * 5
            y = -7 - i * 4 + j * 4.36
            stroke(c, x - 4, y, x + 6, y + 4, 2, 0.52, "435060", 0.26, -0.65)
            stroke(c, x - 1, y + 1, x + 6, y + 4, 0.46, 0.05, "101520", 0.51, 1.2)
    # Feather tips lift along the throat, following the motion of the bow.
    c.restore()
    dry = random.Random(216)
    for j in range(125):
        u = dry.uniform(0.07, 0.53)
        p, q, r, z = [
            np.array(pt)
            for pt in (
                chin,
                (chin[0] + 30 + 2 * reach, chin[1] + 18 - 16 * reach),
                (-51, 33),
                (-6, 32),
            )
        ]
        pt = (
            p * (1 - u) ** 3
            + 3 * q * u * (1 - u) ** 2
            + 3 * r * u**2 * (1 - u)
            + z * u**3
        )
        along = (q - p) * (1 - u) ** 2 + 2 * u * (1 - u) * (r - q) + u * u * (z - r)
        along /= np.linalg.norm(along)
        out = np.array([-along[1], along[0]])
        start = pt - dry.uniform(1, 4) * out
        end = pt + dry.uniform(3.5, 9) * along + dry.uniform(-0.6, 1.8) * out
        stroke(
            c,
            *start,
            *end,
            dry.uniform(0.16, 0.66),
            0.01,
            dry.choice(["151321", "2a2b37", "181821", "100f19"]),
            0.84,
            -0.56
        )
    c.save()
    c.translate(hx, hy)
    c.rotate(a)
    for i in range(105):
        k = g.uniform(-0.94, 0.84)
        y = -18.02 + 8 * k * k
        x = k * 15
        stroke(
            c,
            x,
            y + 1.25,
            x + g.uniform(5, 9),
            y + 0.8 * k + g.uniform(-1.6, 0.6),
            g.uniform(0.12, 0.57),
            0.01,
            g.choice(["1e1c27", "292333", "17131a", "18121c"]),
            0.77,
            -0.56,
        )
    # Swept, broken strokes on the crown and the side of the face.
    c.save()
    g0 = g
    g = random.Random(563)
    for i in range(110):
        angle = g.uniform(0.42, 2.53)
        x = 18 * cos(angle) + 0.1
        y = -15.6 * sin(angle) - 2.4
        h = g.choice(["493e55", "363044", "0c0814", "141122"])
        stroke(
            c,
            x,
            y,
            x + g.uniform(4.6, 10),
            y + 2.5 * cos(angle) - 1.8 * sin(angle) + g.uniform(-1.6, 1.22),
            g.random() * 0.59,
            0.03,
            h,
            0.75,
            -1,
        )
    for i in range(142):
        x = g.uniform(-12, 17)
        y = g.uniform(-6, 3)
        stroke(
            c,
            x,
            y,
            x + g.uniform(1, 8),
            y + g.uniform(4, 10),
            0.37,
            0.03,
            g.choice(["565375", "3c3753", "090712"]),
            g.uniform(0.18, 0.48),
            0.58,
        )
    g = random.Random(13)
    for j in range(214):
        x = g.uniform(-8, 15)
        y = g.uniform(-12, 7)
        stroke(
            c,
            x,
            y,
            x + g.uniform(5, 13),
            y + g.uniform(4, 9),
            0.32,
            0.015,
            g.choice(["655c71", "302e41", "07060f"]),
            0.38,
            0.72,
        )
    g = g0
    c.restore()
    wash(c, -4, -4, 14, 9, "130d13", 0.8)
    # Small cinnabar eye, narrow orbital skin, a single pinpoint of reflected light.
    closed = max(peak(t, p, 0.057) for p in [8.86, 10.84, 12.32, 13.38, 15.71])
    c.save()
    c.translate(-5, -4.4)
    c.scale(1, 1 - 0.97 * closed)
    ellipse(c, 0, 0, 3.79, 3.69, "814533", "0b0a0e", 0.58)
    ellipse(c, 0, 0, 3.18, 3.19, "c3351e")
    ellipse(c, 0, 0.64, 2.86, 2.56, "d24d29")
    ellipse(c, -0.14, look * 0.35, 1.88, 2.03, "130d16")
    ellipse(c, -0.95, -0.89, 0.43, 0.43, "fae6d0")
    c.restore()
    # Tapered horn bill and split lower mandible.
    c.save()
    c.translate(-15, -2)
    c.scale(0.864, 0.882)
    c.translate(15, 2)
    c.save()
    c.translate(-15, 1)
    c.rotate(-0.217 * peak(t, 10.145, 0.166) - 0.243 * peak(t, 13.81, 0.16))
    path(
        c,
        "bcaa83",
        (-25, 3),
        (-18, -2, -5, -2, 2, -3),
        (3, 1),
        (5, 4, 5, 5, 7, 7),
        (-3, 1, -17, 0, -25, 3),
        ink="2b2022",
        r=0.44,
    )
    c.restore()
    c.move_to(-41, 6)
    c.curve_to(-38, -3, -29, -8, -18, -8)
    c.line_to(-14, -6)
    c.line_to(-16, -4)
    c.line_to(-11, -1)
    c.curve_to(-20, -1, -34, -2, -41, 6)
    grad(c, (-22, -8), (-26, 4), ["d6c8a6", "ede9ce", "b9b18f"])
    c.fill_preserve()
    c.set_source_rgb(*rgb("312625"))
    c.set_line_width(0.49)
    c.stroke()
    for j in range(7):
        stroke(
            c,
            -16,
            -7 + j,
            -39,
            3 + j * 0.415,
            0.28,
            0.03,
            "fff8dc" if j < 4 else "90836c",
            0.78,
            3.78,
        )
    for j in range(18):
        stroke(
            c,
            -10,
            -8 + j * 0.37,
            -21 + g.random() * 6,
            -8 + j * 0.32,
            0.29,
            0.03,
            "211c22",
            0.82,
            0.62,
        )
    ellipse(c, -23.6, -4.9, 1.42, 0.65, "3a2d25")
    c.restore()
    c.restore()


def butterfly(c, x, y, t, r):
    c.save()
    c.translate(x, y)
    c.scale(r, r)
    c.rotate(0.18 * sin(5 * t))
    ph = 2 * pi * 3.1 * t + 0.75 * sin(5 * t)
    for s in [-1, 1]:
        c.save()
        c.scale(s * (0.57 + 0.40 * cos(ph)), 1)
        path(
            c,
            "ed6945",
            (0, 4),
            (21, -6, 26, 15, 14, 17),
            (6, 18, 3, 9, 0, 4),
            ink="52273b",
            r=1.58,
        )
        path(
            c,
            "ffab43",
            (1, 4),
            (1, -18, 25, -29, 26, -14),
            (28, -2, 20, 3, 1, 4),
            ink="52273b",
            r=1.61,
        )
        path(c, "ffd76d", (4, -1), (7, -16, 20, -17, 20, -11), (19, -5, 8, -3, 4, -1))
        wash(c, 12, 10, 9, 6, "ffbe4c", 0.84)
        for a, b in [
            (14, -19),
            (23, -16),
            (26, -8),
            (21, -1),
            (21, 7),
            (18, 14),
            (12, 16),
        ]:
            stroke(c, 1, 3, a, b, 0.54, 0.16, "602526", 0.76, -1.7)
        for a, b in [(16, -18), (23, -15), (23, -9), (20, 0), (17, 13)]:
            ellipse(c, a, b, 1.12, 1.12, "fffbd3")
        path(c, None, (0, -6), (2, -16, 6, -16, 7, -16), ink="442037", r=1.11)
        c.restore()
    ellipse(c, 0, 1, 1.94, 10, "481c2b")
    ellipse(c, -1, -7, 2.46, 2.46, "321735")
    c.restore()


def foot(c, X, Y, R, A, f, x, y, side):
    # Shank, scales and two sets of opposed toes
    if f < 0.06:
        return
    u, v = rotate(9 + side * 11, 14, A)
    knee = (X + u * R, Y + v * R)
    x0, y0 = knee
    qx = x0 + R * (25 + 7 * side)
    qy = y0 + R * 9
    tx = fade(qx, x, f)
    ty = fade(qy, y, f)
    ax = fade(x0, tx, 0.57) + R * f * 9
    ay = fade(y0, ty, 0.5)
    stroke(c, x0, y0, ax, ay, R * 9.1, R * 4.25, "191823", 1, -R * 2)
    ellipse(c, ax, ay, R * 4.19, R * 4.21, "1a1721")
    if f < 0.06:
        return
    stroke(c, ax, ay, tx, ty, R * 3.1, R * 2.05, "302830")
    stroke(c, ax, ay, tx, ty, R * 2.63, R * 1.64, "7b7670")
    for i in range(12):
        t = i / 12
        x1 = fade(ax, tx, t)
        y1 = fade(ay, ty, t)
        stroke(c, x1 - 4.2, y1 - 2, x1 + 4.2, y1 + 1.3, 1, 0.14, "373236", 0.9, 0.7)
    ellipse(c, tx, ty, 5.87, 5, "77716b", "362e2c", 0.96)
    for i in range(4):
        s = 1 if i < 2 else -1
        X = tx + s * (13 + 13 * (i % 2)) * f
        Y = ty + 0.315 * (X - tx)
        stroke(c, tx, ty, X, Y, 4.29, 3.38, "453838", 1, -6)
        stroke(c, tx, ty - 1, X, Y, 2.68, 2.48, "998f78", 1, -5.3)
        stroke(c, X, Y, X + s * 1.3, Y + 14 * f, 3.62, 0.33, "241e23", 1, -s * 6.3)
        stroke(c, X, Y, X + s * 1.2, Y + 9 * f, 2, 0.19, "858078", 1, -s * 5)


def cell(k, tr, prior=None):
    t = k / 24

    def C(*ks):
        return curve(t, *ks)

    def P(p, d):
        return peak(t, p, d)

    def S(a, b):
        return smooth(a, b, t)

    bx, by, beak, y, w = tr
    buf = np.zeros((H, W, 4), np.uint8)
    surface = cc.ImageSurface.create_for_data(buf, cc.FORMAT_ARGB32, W, H)
    c = cc.Context(surface)
    c.scale(SCALE, SCALE)
    c.set_line_join(cc.LINE_JOIN_ROUND)
    c.set_line_cap(cc.LINE_CAP_ROUND)
    land = S(10.12, 10.74) * (1 - S(13.39, 14.04))
    folded = S(10.66, 11.09) * (1 - S(13.20, 13.53))
    feet = S(10.37, 10.73) * (1 - S(13.46, 13.83))
    dx, dy = wood(t)
    # Constant angular velocities within each burst; the shoulders carry the glide.
    ph = (
        2 * pi * (4.02 + 1.71 * (t - 10.54) + 0.043 * sin(5 * t))
        if t < 12
        else 2 * pi * (1.70 * (t - 13.50) - 0.07 + 0.04 * sin(t * 5))
    )
    gl = 0.98 * (
        1
        - S(8.25, 8.76)
        + S(9.13, 9.45) * (1 - S(9.62, 10.11))
        + S(14.45, 14.93) * (1 - S(15.22, 15.68))
    )
    X = C(
        (7.5, 863),
        (8.47, 817),
        (9.29, 910),
        (10.29, 848),
        (10.73, 826),
        (13.4, 826),
        (13.88, 743),
        (14.75, 836),
        (15.85, 775),
        (16.6, 759),
    )
    Y = C(
        (7.5, 444),
        (8.38, 426),
        (9.11, 358),
        (10.11, 418),
        (10.46, 351),
        (10.753, 418),
        (13.42, 418),
        (13.92, 365),
        (14.72, 452),
        (15.37, 397),
        (16.5, 486),
    )
    Y += (1 - land) * (-10 * cos(ph - 0.68) * (1 - gl) + 7 * sin(5 * t)) + land * (
        dy + 14 * P(10.81, 0.094) + 16 * P(13.37, 0.105) + 2.2 * sin(5 * t)
    )
    R = C(
        (7.5, 2.36),
        (9.35, 2.02),
        (10.73, 2.49),
        (12.4, 2.58),
        (13.41, 2.47),
        (14.25, 1.99),
        (15.53, 2.38),
        (16.6, 2.06),
    )
    A = (
        C(
            (7.5, 0.066),
            (8.72, 0.15),
            (9.63, -0.083),
            (10.15, 0.09),
            (10.57, 0.49),
            (11.02, 0.61),
            (11.99, 0.412),
            (12.72, 0.599),
            (13.39, 0.503),
            (13.8, 0.22),
            (14.52, -0.13),
            (15.33, 0.166),
            (16.38, 0.048),
        )
        + 0.034 * sin(ph - 0.35) * (1 - land)
        + 0.026 * land * sin(4.4 * t)
    )
    # The eye follows the butterfly down, then the bird straightens to launch.
    newx = C(
        (8.6, 443),
        (9.37, 518),
        (10.11, 487),
        (10.73, 509),
        (11.31, 551),
        (11.98, 442),
        (12.29, 452),
        (13.07, 471),
        (13.85, 415),
        (14.53, 468),
        (15.38, 414),
    )
    newy = C(
        (8.6, 333),
        (9.0, 203),
        (10.18, 256),
        (10.81, 312),
        (11.45, 375),
        (12.02, 393),
        (12.38, 385),
        (12.98, 204),
        (13.77, 162),
        (14.45, 342),
        (15.37, 355),
    )
    f = S(8.36, 8.85) * (1 - S(15.22, 15.74))
    bx = fade(bx, newx + 11 * sin(6 * t) + 30 * P(11.99, 0.24), f)
    by = fade(by, newy + 7 * sin(8 * t), f)
    dip = P(11.99, 0.506)
    hx = -80 + land * (4 - 8 * dip)
    hy = -10 + land * (-10 + 27 * dip) + 2.1 * sin(t * 4)
    headAngle = 0.39 * atan2(
        Y + R * (hx * sin(A) + hy * cos(A)) - by,
        max(87, X + R * (hx * cos(A) - hy * sin(A)) - bx),
    )
    headAngle += (
        -0.25 * dip
        + 0.045 * sin(t * 4.3)
        + 0.105 * P(13.81, 0.235)
        + 0.081 * P(10.145, 0.165)
    )
    for s in [-1, 1]:
        x = 790 + 39 * s
        foot(
            c, X, Y, R, A, feet, x + dx, 566 + 0.309 * (x - 800) + dy - 17 - s * 1.17, s
        )
    c.save()
    c.translate(X, Y)
    c.scale(R, R)
    c.rotate(A)
    if folded < 0.997:
        pinion(c, ph, gl, folded, True)
    c.save()
    c.translate(38, 1)
    c.rotate(
        0.048 * sin(ph - 0.74) * (1 - land)
        + 0.064 * sin(t * 3.42)
        + land * (0.267 + 0.17 * dip)
    )
    for j in [3, -3, 2, -2, 1, -1, 0]:
        quill(
            c,
            0,
            j * 0.54,
            169 - abs(j) ** 1.65 * 2.82,
            6 + j * (3.86 + 2.8 * P(10.42, 0.43)),
            7.16,
            -1.92,
            11 + j,
            2,
        )
    c.restore()
    tor(c, t, hx, hy, headAngle - A, headAngle)
    pinion(c, ph, gl, folded, False)
    c.restore()
    butterfly(c, bx, by, t, 1.55 + 0.22 * sin(2.31 * t))
    surface.flush()
    return buf


if __name__ == "__main__":
    pos = np.loadtxt("position1.txt")
    keys = set(map(int, sys.argv[1:]))
    for row in pos:
        k = int(row[0])
        if keys and k not in keys:
            continue
        a = cell(k, row[1:])
        if a[: px(34), :, 3].any() or a[-px(34) :, :, 3].any():
            print("edge", k)
        cv2.imwrite("frames/1_%03d.png" % k, a, [16, 2])
