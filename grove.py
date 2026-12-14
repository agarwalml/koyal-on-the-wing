from canvas import px, SCALE
import cairocffi as cc, cv2, numpy as np, random as r, math, sys
from math import *

cv2.setNumThreads(6)
W, H = 1600, 900


def rgb(h):
    if type(h) != str:
        return h
    return [int(h[i : i + 2], 16) / 255 for i in (0, 2, 4)]


def mix(h, h2, t):
    return [a * (1 - t) + b * t for a, b in zip(rgb(h), rgb(h2))]


def col(h, a=1):
    c.set_source_rgba(*rgb(h), a)


def grad(x, y, x2, y2, stops):
    g = cc.LinearGradient(x, y, x2, y2)
    for i, cl in enumerate(stops):
        g.add_color_stop_rgb(i / (len(stops) - 1), *rgb(cl))
    c.set_source(g)


def circle(x, y, rad, h, a=1):
    c.new_path()
    c.arc(x, y, rad, 0, tau)
    col(h, a)
    c.fill()


def ball(x, y, w, h, ang, cl, shadow=True):
    c.save()
    c.translate(x, y)
    c.rotate(ang)
    c.scale(w, h)
    c.arc(0, 0, 1, 0, tau)
    dx = -0.39 * cos(ang) - 0.48 * sin(ang)
    dy = 0.39 * sin(ang) - 0.48 * cos(ang)
    g = cc.RadialGradient(dx, dy, 0, dx * 0.07, dy * 0.12, 1.24)
    for j, q in [
        (0, mix(cl, "fff6cf", 0.52)),
        (0.462, cl),
        (0.84, mix(cl, "301e3a", 0.41)),
        (1, mix(cl, "ffe8ba", 0.16)),
    ]:
        g.add_color_stop_rgb(j, *rgb(q))
    c.set_source(g)
    c.fill()
    c.restore()


def line(pts, colr, width):
    c.set_line_cap(cc.LINE_CAP_ROUND)
    c.move_to(*pts[0])
    for p in pts[1:]:
        c.line_to(*p)
    col(colr)
    c.set_line_width(width)
    c.stroke()


def new(w=3200):
    global c, surf, width
    width = w
    surf = cc.ImageSurface(cc.FORMAT_ARGB32, px(w), px(H + 260))
    c = cc.Context(surf)
    c.scale(SCALE, SCALE)
    c.translate(0, 130)


def save(idx, blur):
    surf.flush()
    arr = (
        np.frombuffer(surf.get_data(), np.uint8)
        .reshape(px(H + 260), px(width), 4)
        .copy()
    )
    blur *= SCALE
    if blur > 0:
        if blur > 5:
            w = px(width) // 4
            h = px(H + 260) // 4
            arr = cv2.resize(
                cv2.GaussianBlur(
                    cv2.resize(arr, (w, h), interpolation=cv2.INTER_AREA),
                    (0, 0),
                    blur / 4,
                ),
                (px(width), px(H + 260)),
                interpolation=cv2.INTER_CUBIC,
            )
        else:
            arr = cv2.GaussianBlur(arr, (0, 0), blur)
    np.save("layers/%d_%d" % (m, idx), arr)


def leaf(x, y, l, a, h):
    c.save()
    c.translate(x, y)
    c.rotate(a)
    if m == 2:
        ball(0.53 * l, 0, 0.57 * l, 0.224 * l, 0, h)
    else:
        c.move_to(0, 0)
        c.curve_to(0.3 * l, -0.32 * l, 0.71 * l, -0.212 * l, l, 0)
        c.curve_to(0.61 * l, 0.17 * l, 0.33 * l, 0.36 * l, 0, 0)
        if m == 0:
            col(h)
        else:
            grad(
                0,
                -l * 0.1,
                l * 0.9,
                l * 0.16,
                [mix(h, "17433a", 0.4), h, mix(h, "ffef92", 0.36)],
            )
        c.fill()
    if l > 38 and m != 3:
        c.move_to(0.01 * l, 0)
        c.curve_to(0.22 * l, -0.004 * l, 0.51 * l, 0.035 * l, 0.82 * l, 0)
        c.set_line_width(0.021 * l)
        if m == 0:
            c.set_operator(cc.OPERATOR_CLEAR)
        else:
            col("ffefab", 0.65 if m == 1 else 0.4)
        c.stroke()
        c.set_operator(cc.OPERATOR_OVER)
    c.restore()


def flower(x, y, s, h):
    ang = r.random() * tau
    for j in range(5):
        a = ang + j * 2 * pi / 5
        dx = x + s * 0.518 * cos(a)
        dy = y + s * 0.518 * sin(a)
        if m == 2:
            ball(dx, dy, s * 0.536, s * 0.383, a, h)
        else:
            c.save()
            c.translate(x, y)
            c.rotate(a)
            c.scale(s, s)
            c.move_to(0, 0)
            c.curve_to(0.53, -0.61, 1.221, -0.42, 0.972, -0.005)
            c.curve_to(1.21, 0.36, 0.56, 0.59, 0, 0)
            if m:
                grad(0.2, 0, 1, 0, [mix(h, "ec4961", 0.64), h, mix(h, "fff4dd", 0.66)])
            else:
                col(h)
            c.fill()
            c.restore()
    if m == 2:
        ball(x, y, 0.257 * s, 0.262 * s, 0, "ffbe32")
    elif not m:
        c.set_operator(cc.OPERATOR_CLEAR)
        circle(x, y, s * 0.195, "ffffff")
        c.set_operator(cc.OPERATOR_OVER)
    else:
        circle(x, y, s * 0.223, "ffb633")
        for j in range(7):
            circle(
                x + 0.29 * s * cos(j * 0.897),
                y + 0.29 * s * sin(j * 0.897),
                0.052 * s,
                "fff2a6",
            )


def branch(x, y, ang, ln, rad, lev, h, leafh, flo):
    p = [(x, y)]
    ang += r.uniform(-0.205, 0.205)
    for j in range(5):
        a = ang + 0.21 * sin(j + ang * 3)
        x += cos(a) * ln * 0.20
        y += sin(a) * ln * 0.20
        p.append((x, y))
    line(p, h, rad)
    if m == 2:
        line([(x - 2, y - 3) for x, y in p], mix(h, "fabd70", 0.35), rad * 0.42)
    if lev:
        for k, d in enumerate([-1, 1]):
            branch(
                *p[5 - k],
                ang + d * r.uniform(0.31, 0.81),
                ln * r.uniform(0.634, 0.86),
                rad * 0.69,
                lev - 1,
                h,
                leafh,
                flo
            )
    if lev <= 1:
        for j in range(1, 6):
            ll = ln * r.uniform(0.47, 0.94)
            lcol = r.choice(leafh)
            leaf(*p[j], ll, ang + (-1) ** j * r.uniform(0.58, 1.36), lcol)
        if flo and r.random() < 0.55 and lev == 0:
            flower(
                x,
                y,
                ln * r.uniform(0.293, 0.55),
                r.choice(["ffadc1", "ffc6ab", "ff7e90", "fff3ce"]) if m else h,
            )


def create(m):
    r.seed(m + 132)
    # clouds and distant mist
    new()
    # Painted piles of cumulus, with sunlit rims and broken cirrus.
    if m == 1:
        for j in range(21):
            x = r.uniform(-200, width + 120)
            y = r.uniform(15, 460)
            l = r.uniform(82, 441)
            c.move_to(x, y)
            c.curve_to(x + l * 0.48, y - 18, x + l * 0.94, y - 32, x + l, y - 23)
            c.line_to(x + l * 0.4, y - 3)
            col("ffefe0", r.uniform(0.08, 0.4))
            c.fill()
        for j in range(9):
            x = j * 415 - 100
            y = r.randint(248, 572)
            s = r.randint(59, 129)
            bubbles = []
            for k in range(53):
                dx = r.uniform(-2.7, 2.7)
                radius = (1 - 0.278 * abs(dx)) * s * r.uniform(0.34, 0.94)
                bubbles.append((x + dx * s, y - radius * r.uniform(0.36, 1.73), radius))
            for dx, dy, h, op in [
                (-6, -7, "ffefb9", 0.87),
                (0, 0, "fff5d7", 0.89),
                (10, 24, "ffbb96", 0.64),
                (24, 52, "c48598", 0.39),
                (32, 68, "8881b2", 0.19),
            ]:
                for xx, yy, rd in bubbles:
                    circle(xx + dx, yy + dy, rd, h, op)
            for k in range(161):
                xx, yy, rd = r.choice(bubbles)
                a = r.uniform(3, 5)
                circle(
                    xx + cos(a) * rd,
                    yy + sin(a) * rd,
                    r.uniform(2, 10),
                    "fff5ca",
                    r.uniform(0.04, 0.44),
                )
        for j in range(30):
            x = r.uniform(0, width)
            y = r.uniform(160, 560)
            s = r.uniform(49, 270)
            line([(x, y), (x + s, y - s * 0.053)], "ffe4b5", r.uniform(0.35, 2.8))
    elif m < 3:
        for j in range(11):
            x = r.uniform(0, width)
            y = r.uniform(30, 506)
            s = r.uniform(26, 96)
            if m == 2:
                for k in range(5):
                    ball(
                        x + (k - 2) * s * 0.62,
                        y + 0.22 * abs(k - 2) * s,
                        s * 0.98,
                        s * (1.08 - 0.24 * abs(k - 2)),
                        0,
                        "fff3d8",
                    )
            else:
                for k in range(21):
                    dx = r.uniform(-2.3, 2.3)
                    circle(
                        x + s * dx,
                        y - 0.27 * s * r.random(),
                        s * (0.96 - 0.33 * abs(dx)) * r.uniform(0.34, 1.04),
                        "fff3ca" if m == 1 else "ffe895",
                        0.45 if m else 0.095,
                    )
    else:
        for i in range(730):
            x = r.random() * width
            y = r.random() * 1150 - 120
            circle(
                x,
                y,
                r.uniform(24, 199),
                r.choice(
                    [
                        "63783a",
                        "788e47",
                        "dbe288",
                        "16452b",
                        "3a6946",
                        "fff1b5",
                        "bfd676",
                    ]
                ),
                r.uniform(0.26, 0.88),
            )
    save(0, [5, 2, 3, 55][m])
    for l in range(3):
        new(3200 if l < 2 else 4800)
        if m < 3:
            hc = [
                ["e69b4b", "bd6037", "813534"],
                ["af8394", "705d87", "423c6a"],
                ["6ab1af", "358487", "24746a"],
            ][m][l]

            def Y(x):
                return (
                    (626 if m == 1 else 520)
                    + 105 * l
                    + 87 * cos(0.0037 * x + 1.2 * l)
                    + 55 * sin(x * 0.0082 + l * 5)
                    + 16 * sin(0.021 * x)
                )

            c.move_to(0, 1060)
            for x in range(0, width + 4, 4):
                c.line_to(x, Y(x))
            c.line_to(width, 1060)
            c.close_path()
            grad(0, 441 + 110 * l, 0, 900 + 24 * l, [hc, mix(hc, "fff4ca", 0.56)])
            c.fill()
            for x in range(0, width, 13 if m != 2 else 67):
                y = Y(x) + 10
                rad = r.uniform(12, 59) if m == 2 else r.uniform(7, 27)
                if m == 2:
                    ball(
                        x,
                        y,
                        rad * 1.36,
                        rad * 1.58,
                        0,
                        mix(hc, "8ed052", r.random() * 0.42),
                    )
                else:
                    for k in range(9):
                        circle(
                            x + r.uniform(-rad, rad),
                            y + r.uniform(-rad, rad),
                            r.uniform(4, rad),
                            mix(hc, "fff5aa", r.random() * 0.10),
                            0.86,
                        )
            for i in range(25 if l > 0 else 7):
                x = r.uniform(20, width - 20)
                y = Y(x) + 22
                s = r.uniform(37, 94) * (1.5 if l == 2 else 1)
                if not m:
                    branch(x, y, -1.58, s * 0.62, s * 0.077, 3, hc, [hc], False)
                elif m == 1:
                    h = mix(hc, "084450", 0.18)
                    line([(x, y), (x - 3, y - s)], h, 5)
                    for k in range(75):
                        a = r.random() * tau
                        d = r.random()
                        dy = 0.37 * s * d * sin(a)
                        circle(
                            x + 0.44 * s * d * cos(a),
                            y - 0.84 * s + dy,
                            r.uniform(5, 17),
                            mix(h, "ff9960", r.random() * 0.30 + 0.113 - 0.38 * dy / s),
                        )
                else:
                    ball(x, y - s * 0.45, s * 0.107, s * 0.652, -0.1, "926141")
                    ball(
                        x - 5,
                        y - s,
                        s * 0.45,
                        s * 0.68,
                        0,
                        r.choice(["abc447", "42a486", "c3d271"]),
                    )
        else:
            for j in range(15):
                x = r.uniform(0, width)
                if l > 0:
                    branch(
                        x,
                        1020,
                        -1.69,
                        r.uniform(170, 310),
                        r.uniform(17, 51),
                        3,
                        "425037",
                        ["417745", "92ac48", "244934", "7e9038", "bdc659"],
                        True,
                    )
                for k in range(20):
                    y = r.uniform(-111, 989)
                    radius = r.uniform(7, 38) * (l + 1) * 0.61
                    circle(
                        x + r.gauss(0, 137),
                        y,
                        radius,
                        r.choice(["fffacf", "e3d877", "fff6b9", "8eb453", "faffdc"]),
                        r.random() ** 2 * 0.52,
                    )
        if m == 1 and l == 2:
            # Thin, wind-bent orchard trees with luminous sprays of flowers.
            g = r.Random(82)
            for x in range(200, width - 90, 495):
                y = Y(x) + 17
                h = g.uniform(156, 245)
                d = g.uniform(-0.21, 0.21) * h
                root = (x + d * 0.46, y - 0.46 * h)
                line([(x, y), root], "503451", 7)
                for j in range(-1, 2):
                    tx = x + d + j * h * 0.37
                    ty = y - h + abs(j) * h * g.uniform(0.126, 0.32)
                    joint = (tx - 0.12 * d - j * 18, ty + 0.19 * h)
                    line([root, joint], "503451", 4)
                    for i in range(-2, 3):
                        xx = tx + i * 15
                        yy = ty + abs(i) * 3 + g.uniform(-5, 5)
                        line([joint, (xx, yy)], "503451", 2.1)
                        for a in range(34):
                            u = g.gauss(0, 11)
                            v = g.gauss(-3, 6)
                            circle(
                                xx + u,
                                yy + v,
                                g.uniform(1, 8),
                                mix(
                                    "ffe6b1", "fffade", min(1, max(0, 0.32 - 0.06 * v))
                                ),
                                g.uniform(0.08, 0.44),
                            )
        save(l + 1, [[4.2, 2.2, 1.4], [3, 1.52, 0.62], [5, 3.3, 2], [9, 19, 34]][m][l])
    for l in range(2):
        new(5600)
        h = ["401e2b", "6d3944", "744538", "362932"][m]
        leafh = [
            [h],
            ["34305a", "753961", "bc5262", "e98067", "493056"],
            ["447b40", "93bf44", "4a9146", "76b441"],
            ["3c591f", "91a936", "a6bf32", "355f23", "cfdd49"],
        ][m]
        for x in range(70, width, 596 if l == 0 else 1120):
            side = r.choice([-1, 1])
            branch(
                x,
                -95,
                pi / 2 + side * 0.96,
                r.uniform(138, 206),
                r.uniform(15, 27),
                3,
                h,
                leafh,
                True,
            )
            branch(
                x + r.uniform(-290, 270),
                1019,
                -pi / 2 + r.uniform(-0.95, 0.95),
                r.uniform(124, 198),
                r.uniform(15, 30),
                3,
                h,
                leafh,
                True,
            )
        save(4 + l, [[1.3, 4.6], [0.45, 3.6], [1.1, 5], [16, 33]][m][l])


for m in map(int, sys.argv[1:]):
    create(m)
