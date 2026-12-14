from math import *


def smooth(a, b, t):
    u = min(1, max(0, (t - a) / (b - a)))
    return u * u * (3 - 2 * u)


def peak(t, c, w):
    return exp(-(((t - c) / w) ** 2))


def curve(t, *keys):
    for (x, y), (X, Y) in zip(keys, keys[1:]):
        if t <= X:
            return y + (Y - y) * smooth(x, X, t)
    return keys[-1][-1]


def perch(t):
    return (
        1
        - smooth(2.95, 3.67, t)
        + smooth(18.84, 19.82, t)
        - smooth(24.4, 25.26, t)
        + smooth(30.19, 31.28, t)
    )


def shower(t):
    return smooth(14.0, 17.25, t) * (1 - smooth(21.85, 24.0, t))


def travel(t):
    # integral of camera velocity with smooth starts and stops
    def r(t, a, b):
        u = smooth(a, b, t)
        if t <= a:
            return 0
        if t > b:
            return t - (a + b) / 2
        f = (t - a) / (b - a)
        return (b - a) * (f**3 - 0.5 * f**4)

    return (
        r(t, 3, 3.97)
        - r(t, 18.29, 19.85)
        + r(t, 24.55, 25.46)
        - r(t, 29.95, 31.35)
        + 0.26 * (r(t, 10, 11) - r(t, 14, 15))
    )


def flight(t):
    phase = (
        2
        * pi
        * (
            1.47 * t
            + 0.095 * sin(2.16 * t)
            + 0.091 * sin(3.41 * t)
            + 0.32 * max(0, t - 13.5)
            + 0.31 * max(0, t - 24.65)
        )
    )
    glide = sum(
        smooth(a, a + 0.54, t) * (1 - smooth(b - 0.54, b, t))
        for a, b in [
            (4.9, 6.3),
            (7.54, 8.64),
            (9.63, 12.52),
            (14, 15.2),
            (17.4, 18.7),
            (25.54, 27.1),
            (28.24, 30.12),
        ]
    )
    return phase, glide


def sing(t):
    return sum(
        peak(t, z + 0.105, 0.074) + peak(t, z + 0.45, 0.163)
        for z in [1.24, 21.49, 31.7]
    )


def wood(t):
    # The orchard scrolls to rest. A spring in the twig absorbs the landing.
    x = -1940 * (1 - smooth(8.40, 10.72, t)) + 1970 * smooth(13.51, 15.63, t)
    y = 172 * (1 - smooth(9.29, 10.73, t)) + 158 * smooth(13.53, 14.61, t)
    y += (
        9 * peak(t, 10.814, 0.069)
        - 3 * peak(t, 10.94, 0.091)
        + 3 * peak(t, 13.413, 0.058)
        - 6 * peak(t, 13.569, 0.069)
    )
    return x, y
