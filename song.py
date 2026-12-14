import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve
from scipy.io.wavfile import write
from math import pi

sr = 48000
D = 36
N = sr * D
A = np.zeros((N, 2))
R = np.random.default_rng(65)


def T(d):
    return np.arange(int(d * sr)) / sr


def put(t, a, p=0):
    i = int(t * sr)
    l = min(len(a), N - i)
    if l > 0:
        A[i : i + l] += a[:l, None] * np.array([np.sqrt(1 - p), np.sqrt(1 + p)])


def tone(n):
    return 440 * 2 ** ((n - 69) / 12)


def pluck(t0, n, v, p=0, d=0.52, bell=0):
    t = T(d * 6)
    f = tone(n)
    ph = 2 * pi * f * t
    w = sum(
        a
        * np.sin(ph * j * (1 + 0.00013 * j * j))
        * np.exp(-t / d * (1 + 0.6 * (j - 1)))
        for j, a in [(1, 1), (2, 0.41), (3, 0.2), (4, 0.12), (5, 0.1), (6, 0.054)]
    )
    w += 0.32 * bell * np.sin(ph * 3.985) * np.exp(
        -t / (d * 0.45)
    ) + 0.16 * bell * np.sin(ph * 6.116) * np.exp(-t / (d * 0.33))
    w *= 1 - np.exp(-t / 0.0027)
    put(t0, w * v, p)


def string(t0, n, v, d, p):
    t = T(d + 1.12)
    f = tone(n)
    ph = 2 * pi * f * t + 0.067 * np.sin(29 * t)
    w = sum(
        (
            np.sin(ph * k + offset)
            + 0.23 * np.sin(2 * ph * k + offset)
            + 0.112 * np.sin(3 * ph * k)
        )
        for k, offset in [(1.003, 0.7), (0.998, 0.35), (1, 1.6)]
    )
    env = (1 - np.exp(-t / 0.21)) * np.exp(-np.maximum(0, t - d) * 4.1)
    put(t0, v * w * env, p)


def wind(t0, d, v, lo, hi, p=0):
    t = T(d)
    w = sosfilt(
        butter(3, [lo, hi], btype="bandpass", fs=sr, output="sos"),
        R.normal(size=len(t)),
    )
    w /= np.std(w)
    put(t0, w * v * np.sin(t * pi / d) ** 2, p)


def call(t0, f, v, p):
    for delay, step, d in [(0, 1, 0.231), (0.228, 1.41, 0.539)]:
        t = T(d)
        u = t / d
        note = (
            f
            * step
            * (
                0.858
                + 0.214 * (1 - np.exp(-u * 10))
                - 0.085 * u * u
                + 0.006 * np.sin(49 * t)
            )
        )
        ph = np.cumsum(note) * 2 * pi / sr
        w = np.sin(ph) + 0.19 * np.sin(2 * ph + 0.8) + 0.028 * np.sin(3 * ph)
        put(t0 + delay, w * v * np.sin(pi * u) ** 1.34, p)


import timeline

# D major with a quieter B minor passage for the rain
Dmaj = [50, 57, 64, 66, 69]
Bm = [47, 54, 62, 66, 71]
G = [43, 50, 59, 62, 69]
A7 = [45, 52, 61, 67, 69]
Em = [40, 52, 59, 62, 67]
chords = [Dmaj, G, Bm, A7, Dmaj, G, Em, A7, Bm, Em, G, A7, G, Dmaj, Bm, G, A7, Dmaj]
for i, ch in enumerate(chords):
    t = i * 2 + 0.04
    amp = [
        0.68,
        0.82,
        0.96,
        1,
        1,
        1,
        0.89,
        0.86,
        0.74,
        0.68,
        0.65,
        0.75,
        0.87,
        1,
        0.98,
        0.84,
        0.68,
        0.62,
    ][i]
    for j, n in enumerate(ch):
        string(
            t,
            n,
            (0.014 if j < 2 else 0.006) * amp,
            1.87 if i < 17 else 1.06,
            [-0.35, 0.34, -0.43, 0.44, 0.16][j],
        )
    seq = [0, 1, 2, 3, 1, 4, 3, 2] if i % 2 else [0, 2, 1, 3, 4, 3, 2, 1]
    for j, idx in enumerate(seq):
        if (i in (0, 1, 8, 9, 10, 16, 17) and j % 2) or (i == 17 and j > 4):
            continue
        pluck(
            t + j * 0.25 + R.uniform(0, 0.016),
            ch[idx],
            (0.074 if not j else (0.037 if j % 2 else 0.050)) * amp,
            (-1) ** j * 0.25,
            0.37 if j else 0.65,
            0.2,
        )
    if i in (2, 3, 4, 5, 6, 7, 12, 13, 14):
        for j in range(4):
            a = T(0.21)
            put(
                t + 0.5 * j,
                0.069
                * np.sin(2 * pi * (89 * a + 2.8 * (1 - np.exp(-a * 24))))
                * np.exp(-a * 26)
                * np.minimum(1, 420 * a),
            )
            wind(t + 0.25 + 0.5 * j, 0.075, 0.006, 3300, 8300, 0.21)
# The butterfly motif is passed between the hands of a pitched percussion instrument
phrases = [
    [(0.36, 78), (0.72, 81), (1, 86)],
    [(0.22, 83), (0.73, 81), (1.26, 79)],
    [(0, 78), (0.52, 81), (0.76, 83), (1.24, 86), (1.78, 83)],
    [(0, 81), (0.8, 76), (1.29, 78), (1.5, 81)],
    [(0, 86), (0.5, 88), (0.78, 90), (1.31, 88), (1.53, 86)],
    [(0, 83), (0.53, 81), (1.2, 79), (1.75, 78)],
    [(0, 76), (0.75, 79), (1.22, 83), (1.49, 86)],
    [(0, 85), (0.76, 81), (1.52, 76)],
    [(0.02, 74), (0.83, 71), (1.45, 69)],
    [(0.1, 67), (0.98, 71)],
    [(0.19, 71), (0.5, 74), (1, 79)],
    [(0.51, 76), (1, 81), (1.26, 83), (1.5, 85)],
    [(0, 86), (0.39, 83), (0.77, 79), (1.28, 81), (1.51, 83)],
    [(0, 86), (0.75, 88), (1, 90), (1.51, 86)],
    [(0, 83), (0.5, 78), (1.28, 81), (1.58, 78)],
    [(0, 79), (0.48, 78), (1.11, 74)],
    [(0.55, 76), (0.93, 81), (1.43, 85)],
    [(0, 86), (0.32, 90), (0.62, 93)],
]
for i, notes in enumerate(phrases):
    for j, (a, n) in enumerate(notes):
        t = 2 * i + a + 0.035
        pluck(
            t,
            n,
            (0.06 if j == 0 else 0.042) * (0.68 if i in [8, 9, 10] else 1),
            0.285 * np.sin(2 * t),
            0.48 if i != 17 else 0.66,
            1.12,
        )
for i in (3.26, 8, 16, 24.69, 26, 33.87):
    wind(i - 0.45, 0.89, 0.032, 133, 871)
    wind(i - 0.31, 0.6, 0.012, 1701, 5802)
    for j, n in enumerate([78, 81, 86, 88, 93] if i != 16 else [85, 81, 76, 73, 69]):
        pluck(i - 0.16 + j * 0.061, n, 0.024, -0.62 + j * 0.32, 0.428, 1.17)
for start, pitch, amp, pan in [
    (1.24, 543, 0.099, -0.1),
    (21.49, 525, 0.08, 0.11),
    (31.7, 553, 0.12, -0.16),
]:
    call(start, pitch, amp, pan)
# Two soft rising notes aligned with the painted bill and the butterfly's loop.
for when, dur, freq in [(10.145, 0.389, 558), (13.81, 0.316, 687)]:
    t = T(dur)
    u = t / dur
    hz = freq * (
        0.876 + 0.221 * np.sin(u * pi * 0.815) + 0.028 * u + 0.009 * np.sin(45 * t)
    )
    a = np.cumsum(hz) * 2 * pi / sr
    phrase = (np.sin(a) + 0.175 * np.sin(2 * a + 0.67) + 0.041 * np.sin(3 * a)) * (
        np.sin(pi * u) ** 1.38
    )
    put(when - dur / 2, phrase * 0.067, -0.17)
    put(when - dur / 2 + 0.16, phrase * 0.008, 0.25)
# Layer wing thrusts, ambient wind, a brief shower and distinct falling droplets
t = 0
while t < 35.8:
    phase, gl = timeline.flight(t)
    if np.sin(phase) < 0 and np.sin(timeline.flight(t + 0.01)[0]) >= 0:
        v = 0.023 * (1 - timeline.perch(t)) * (1 - gl)
        if v > 0.001:
            wind(t + 0.024, 0.24, v, 170, 1250, 0.226 * np.sin(t * 4))
    t += 0.01
for j in range(2):
    pan = j * 1.5 - 0.75
    wind(0, 36, 0.005, 600, 3980, pan)
    wind(13, 12, 0.016, 127, 1450, pan)
    wind(14, 10, 0.025, 1212, 8045, pan)
    wind(24, 12, 0.007, 440, 2540, pan)
for j in range(268):
    t = R.uniform(14.1, 24.01)
    a = T(0.053)
    f = R.uniform(560, 3244)
    w = (
        np.sin(2 * pi * f * (a + 0.003 * np.exp(-a * 294)))
        * np.exp(-a * 115)
        * np.minimum(1, a * 1633)
    )
    put(t, w * R.uniform(0.014, 0.039) * timeline.shower(t), R.uniform(-0.91, 0.91))
for j in range(2):
    t = T(2.2)
    ir = R.normal(size=len(t)) * np.exp(-3.9 * t) * np.minimum(1, t / 0.023)
    ir /= np.linalg.norm(ir)
    A[:, j] += 0.24 * fftconvolve(A[:, j], ir)[:N]
A *= np.minimum(1, T(D) * 8)[:, None] * np.minimum(1, (D - T(D)) / 1.21)[:, None]
A = np.tanh(A * 2.51) * 0.9
# Eight new bars at the same pulse. Retain the resonances across both edits.
base = A
N = 44 * sr
A = np.zeros((N, 2))


def chip(start, n, d, v, p=0, kind=0):
    t = T(d + 0.061)
    x = 2 * pi * t * tone(n) + 0.026 * np.sin(36 * t)
    # Band limited pulse and triangle oscillators, with a gentle analog envelope.
    if kind == 0:
        w = sum(np.sin(x * k) / k for k in [1, 3, 5, 7, 9] if k * tone(n) < 13900)
    elif kind == 1:
        w = sum(np.sin(x * k + pi * 0.5) / k**2 for k in [1, 3, 5, 7, 9, 11])
    else:
        w = sum(
            np.cos(x * k) * np.sin(k * 0.27 * pi) / k
            for k in range(1, 9)
            if k * tone(n) < 13600
        )
    env = (
        (1 - np.exp(-t / 0.004))
        * np.exp(-np.maximum(0, t - d) * 95)
        * (0.58 + 0.42 * np.exp(-9 * t))
    )
    put(16 + start, w * v * env, p)
    if not kind:
        put(16.19 + start, w * v * env * 0.166, -p - 0.16)
        put(16.37 + start, w * v * env * 0.066, p)


for i, ch in enumerate([Dmaj, G, Em, A7]):
    for j in range(8):
        t = i * 2 + 0.25 * j
        if i == 1 and j >= 5:
            continue
        chip(t, ch[[0, 2, 1, 3, 4, 2, 1, 3][j]] + 12, 0.143, 0.047, (-1) ** j * 0.47, 2)
        if j % 2 == 0:
            chip(t, ch[0] + (7 if j == 6 else 0), 0.36, 0.123, -0.12, 1)
            a = T(0.115)
            put(
                16 + t,
                0.105
                * np.sin(2 * pi * (61 * a + 2.25 * (1 - np.exp(-54 * a))))
                * np.exp(-a * 26)
                * np.minimum(1, 610 * a),
            )
        elif i != 2:
            wind(16 + t, 0.076, 0.018, 3457, 8901, 0.18)
for i, phrase in enumerate(
    [
        [
            (0, 78, 0.22),
            (0.25, 81, 0.18),
            (0.5, 86, 0.38),
            (1, 90, 0.167),
            (1.25, 88, 0.17),
            (1.5, 86, 0.33),
        ],
        [(0, 83, 0.36), (0.47, 81, 0.15), (0.75, 79, 0.52)],
        [(0.02, 76, 0.22), (0.26, 83, 0.41), (1.17, 79, 0.19), (1.45, 83, 0.36)],
        [
            (0, 81, 0.32),
            (0.51, 85, 0.17),
            (0.76, 86, 0.17),
            (1, 88, 0.31),
            (1.5, 85, 0.14),
            (1.72, 81, 0.12),
        ],
    ]
):
    for t, n, d in phrase:
        chip(i * 2 + t, n, d, 0.079, -0.24 + 0.12 * i)
call(19.24, 533, 0.065, 0.22)
for j, n in enumerate([74, 78, 81, 86, 90, 93]):
    chip(-0.275 + j * 0.046, n, 0.08, 0.036, -0.40 + 0.14 * j, 2)
    pluck(23.68 + j * 0.061, n, 0.024, 0.48 - 0.17 * j, 0.232, 0.82)
wind(15.95, 8.04, 0.006, 800, 4300, 0.55)
for i in range(2):
    t = T(1.3)
    ir = R.normal(size=len(t)) * np.exp(-5.8 * t) * np.minimum(1, t / 0.011)
    ir /= np.linalg.norm(ir)
    A[:, i] += 0.15 * fftconvolve(A[:, i], ir)[:N]
A = 0.85 * np.tanh(A * 1.42)
t = T(36)
A[: len(t)] += base * np.clip((16.32 - t[:, None]) / 0.39, 0, 1)
A[8 * sr :] += base * np.clip((t[:, None] - 15.63) / 0.39, 0, 1)
A = np.clip(A, -0.93, 0.93)
write("score.wav", sr, (A * 32767).astype(np.int16))
