import numpy as np, cv2, cupy as c, math, random, sys, os, subprocess
from cupyx.scipy.ndimage import (
    gaussian_filter as blur,
    maximum_filter as grow,
    minimum_filter as shrink,
)
from math import sin, cos, pi, exp

cv2.setNumThreads(3)
from canvas import H, W, SCALE, px

# Keep motion and light positions in the authored coordinate system.
Y, X = c.indices((H, W), dtype=c.float32)
X = (X + 0.5) / SCALE - 0.5
Y = (Y + 0.5) / SCALE - 0.5


def color(h):
    return c.array([int(h[j : j + 2], 16) for j in (4, 2, 0)], c.float32)


def field(a):
    return a[:, :, None]


def clip(x):
    return c.clip(x, 0, 1)


def mix(a, b, x):
    return a + (b - a) * x


def smooth(x):
    q = clip(x)
    return q * q * (3 - 2 * q)


def noise(seed, h, w):
    a = np.random.default_rng(seed).standard_normal((h, w)).astype("f")
    return c.asarray(cv2.resize(a, (W, H), interpolation=cv2.INTER_CUBIC))


grain = noise(1, H, W)
weave = (
    grain * 3
    + noise(2, 325, 602) * 2.26
    + noise(3, 222, 39) * 2
    + noise(4, 23, 218) * 2
    + noise(5, 47, 54) * 1.7
    + 1.21 * c.sin(Y * 1.58)
    + 0.88 * c.cos(X * 1.67)
)
cloudnoise = noise(9, 12, 25) + 0.5 * noise(10, 32, 56) + 0.29 * noise(11, 91, 130)


def over(bg, layer, a=1):
    return bg * (1 - layer[:, :, 3:] * a / 255) + layer[:, :, :3] * a


layers = {}
for m in range(4):
    layers[m] = [c.asarray(np.load("layers/%d_%d.npy" % (m, i))) for i in range(6)]
# Blend the overlap zones of each cycling grove.
for m in range(4):
    for i in range(6):
        a = layers[m][i]
        n = px(400)
        alpha = smooth(c.linspace(0, 1, n, dtype=c.float32))[None, :, None]
        a[:, -n:] = mix(a[:, -n:].astype("f"), a[:, :n].astype("f"), alpha)
        layers[m][i] = a[:, n:]
import timeline as story

tracks = [
    {int(row[0]): tuple(map(float, row[1:])) for row in np.loadtxt(f"position{i}.txt")}
    for i in range(4)
]
# Streaks are sampled analytically along the rain velocity in separate depths.
rain = c.ElementwiseKernel(
    "float32 x,float32 y,float32 t,float32 wind,float32 speed,float32 spacing,float32 len,float32 rad",
    "float32 rain",
    """
 float u=(x-y*wind)/spacing;
 float v=(y-t*speed)/(spacing*1.43f);
 int iu=(int)floorf(u),iv=(int)floorf(v);
 unsigned int n=iu*1597334677U ^ iv*3812015801U;
 n=(n^(n>>16))*0x7feb352dU;n=(n^(n>>15))*0x846ca68bU;n^=n>>16;
 float a=(u-iu-.09f-.82f*float(n & 1023)/1024.f)*spacing;
 float b=(v-iv-.255f-.49f*float((n>>10)&1023)/1024.f)*spacing*1.43f;
 rain=fmaxf(0.f,1.f-fabsf(a)/rad)*fmaxf(0.f,1.f-fabsf(b)/len)*(.3f+.7f*float((n>>20)&255)/255.f);
""",
    "monsoon",
)


def drizzle(t, nearness):
    spec = [(1072, 42, 16, 1.68), (1401, 88, 27, 2.65), (1886, 167, 41, 4.6)][nearness]
    return rain(X, Y, t, 0.268 + 0.069 * story.shower(t), *spec)


def weather(bg, t, m, bx, by):
    amt = story.shower(t) if m != 1 else 0
    air = story.peak(t, 11.27, 1.4)
    if amt:
        sh = field(clip((0.61 + 0.43 * (1 - Y / 900) + 0.044 * cloudnoise) * amt))
        bg = mix(bg, bg * color("69809f") / 255 + color("192445"), 0.912 * sh)
        dry = (
            story.smooth(19.67, 20.46, t)
            * smooth((Y - 361) / 150)
            * smooth((X - 785) / 136)
            * smooth((1364 - X) / 97)
        )
        bg += field(
            (drizzle(t, 0) * 0.406 + drizzle(t, 1) * 0.72) * amt * (1 - dry)
        ) * color("d0f2ff")
        if t > 19.4:
            shelter = story.smooth(19.4, 20.54, t)
            glow = field(c.exp(-((X - bx) ** 2 + (Y - by) ** 2) / 86000))
            bg += glow * color("ffd68e") * 0.286 * amt * shelter
    if m == 2 and t > 22:
        arc = c.sqrt((X - 941) ** 2 + (Y - 1030) ** 2) - 843
        amount = story.smooth(22.08, 24.32, t) * (1 - story.smooth(25.08, 25.96, t))
        for j, h in enumerate(["9880ff", "73dfff", "a7ffad", "ffe990", "ff9475"]):
            bg = mix(
                bg,
                color(h),
                field(c.exp(-(((arc - 18 * j) / 19) ** 2))) * 0.425 * amount,
            )
    if m == 3:
        # backlit foliage highlights, with a shallow lens
        r = random.Random(194)
        for i in range(54):
            z = r.random()
            x = (
                r.uniform(0, 1940)
                + story.travel(t) * (65 + z * 187)
                + 9 * sin(t * 1.8 + i)
            ) % 1940 - 165
            y = r.uniform(-70, 935) + 7 * sin(t * 0.94 + i)
            R = 9 + z * 46
            sz = px(1.55 * R)
            l = max(0, px(x) - sz)
            h = min(W, px(x) + sz)
            j = max(0, px(y) - sz)
            u = min(H, px(y) + sz)
            if l >= h or j >= u:
                continue
            a = ((X[j:u, l:h] - x) ** 2 + (Y[j:u, l:h] - y) ** 2) / R**2
            light = (
                (0.073 + 0.044 * cos(1.6 * t + i))
                * smooth((1.49 - a) / 0.78)
                * (0.74 + 0.27 * a)
            )
            bg[j:u, l:h] += field(light) * color("fff2bf")
    return bg


def magic(bg, t, m, f, bx, by):
    amount = (1 - 0.93 * story.perch(t)) * (1 - 0.7 * story.shower(t))
    if t < 3:
        amount = 0.57
    bg += (
        field(c.exp(-((X - bx) ** 2 + (Y - by + 19) ** 2) / 10290))
        * color("ffba4a")
        * (0.19 + 0.14 * amount)
    )
    if amount > 0.15:
        for j in range(1, 23):
            k = max(min(tracks[m]), f - j // 2 - 1)
            a, b = tracks[m][k][:2]
            xx = (
                a
                + j * (7.4 + 1.4 * sin(31 * j)) * (1 - story.perch(t))
                + 0.64 * j * sin(j * 2.7 + t * 3)
            )
            yy = b + j * 1.61 * sin(j * 2.39 + t * 3.6) - 0.42 * j
            if j < 4:
                continue
            i = max(0, px(xx) - px(14))
            h = min(W, px(xx) + px(15))
            l = max(0, px(yy) - px(14))
            u = min(H, px(yy) + px(15))
            if i >= h or l >= u:
                continue
            d = (X[l:u, i:h] - xx) ** 2 + (Y[l:u, i:h] - yy) ** 2
            bg[l:u, i:h] += (
                field(0.9 * c.exp(-d / 6.2) + 0.22 * c.exp(-d / 76))
                * amount
                * (1 - j / 23)
                * color("ffda72")
            )
    return bg


def scroll(m, i, t):
    a = layers[m][i]
    w = a.shape[1]
    d = (
        ([42, 65, 112, 193, 291, 370] if m == 1 else [42, 93, 196, 355, 718, 1438])[i]
        * story.travel(t)
    ) * [0.66, 0.95, 0.74, 1.36][m]
    u = (
        w
        - W
        - SCALE
        * ([390, 92, 560, 70, 110, 381][i] + d + (405 if m == 1 and i == 3 else 0))
    ) % w
    v = (
        130
        + ([11, 16, 24, 32, 42, 46][i]) * sin(2 * t - 0.34)
        + [0, 1, 1.8, 2.2, 4, 8][i] * sin(t * 3 + i)
    )
    v = (
        130
        + (v - 130) * (1 - 0.83 * story.perch(t))
        - story.peak(t, 11.45, 1.43) * 67
        + story.peak(t, 13.15, 0.842) * 36
    )
    v *= SCALE
    x, y = int(u), int(v)
    du = u - x
    dv = v - y
    if x + W + 1 <= w:
        b = a[y : y + H + 1, x : x + W + 1]
    else:
        b = c.concatenate(
            (a[y : y + H + 1, x:], a[y : y + H + 1, : x + W + 1 - w]), axis=1
        )
    b = b.astype("f")
    b = mix(b[:-1], b[1:], dv)
    b = mix(b[:, :-1], b[:, 1:], du)
    # Integrate horizontal pan over a partial-frame shutter. Keep clay on twos.
    if i >= 3 and m not in (1, 2):
        width = (
            (story.travel(t + 0.010) - story.travel(t - 0.010))
            * [42, 93, 196, 355, 718, 1438][i]
            * [0.66, 0.95, 0.74, 1.36][m]
        )
        if width > 1.8:
            b = blur(b, (0, width * SCALE * 0.273, 0), mode="nearest", truncate=2.6)
    return b


def load_rgba(path):
    pixels = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if pixels is None or pixels.shape != (H, W, 4):
        raise ValueError(f"Expected a UHD RGBA frame at {path}")
    return c.asarray(pixels, dtype=c.float32)


def bird(m, k, prev):
    if m == 2:
        k = k // 2 * 2
    f = "frames/%d_%03d.png" % (m, k)
    if prev:
        import glob

        f = min(glob.glob("bird/%d_*.png" % m), key=lambda s: abs(int(s[-7:-4]) - k))
    q = load_rgba(f)
    alp = q[:, :, 3] / 255
    if m == 1:
        # Premultiplied ink layer rendered on a transparent cel.
        edge = 0.32 * grow(alp, 5) + 0.68 * alp
        q[:, :, :3] += field(edge - alp) * color("28203c")
        q[:, :, 3] = edge * 255
        q = blur(q, (0.79, 0.79, 0))
    elif m == 0:
        decor = clip((q[:, :, 1] - 38) / 66) * clip((q[:, :, 2] - 64) / 65)
        bx, by = tracks[m][k][:2]
        safe = clip((((X - bx) ** 2 + (Y - by) ** 2) ** 0.5 - 125) / 37)
        q[:, :, 3] = alp * (1 - decor * 0.971 * safe) * 255
        q[:, :, :3] = mix(q[:, :, :3], color("301629"), 0.13) * q[:, :, 3:] / 255
        q = blur(q, (2.54, 2.54, 0))
    else:
        q[:, :, :3] *= field(alp)
        if m == 2:
            q[:, :, :3] = mix(q[:, :, :3], blur(q[:, :, :3], (1.05, 1.05, 0)), 0.36)
        if m == 3 and not prev and k <= 752:
            orig = q.copy()
            q *= 0.70
            for phase in ["plus", "minus"]:
                other = load_rgba(f.replace("frames", phase))
                other[:, :, :3] *= other[:, :, 3:] / 255
                q += other * 0.15
            speed = clip(c.abs(q[:, :, 3] - orig[:, :, 3]) / 53)
            region = smooth((X - 612) / 145) * smooth((1322 - X) / 172)
            fast = blur(speed, (7 * SCALE, 4 * SCALE))
            q = mix(
                q, blur(q, (10 * SCALE, 3 * SCALE, 0)), field(clip(fast * 1.6) * region)
            )
            q = mix(orig, q, field(0.22 + 0.78 * region))
            # Roll down the long specular flash from the banking tail.
            mask = (
                smooth((X - 927) / 225)
                * story.smooth(27.14, 27.8, k / 24)
                * (1 - story.smooth(29.72, 30.34, k / 24))
            )
            q[:, :, :3] *= field(1 - 0.477 * mask * smooth((q[:, :, 1] - 35) / 117))
    return q


# Floating blossom petals projected as curved shells, rotating about three axes
petals = []
for m in range(4):
    r = random.Random(12 + m)
    petals.append(
        [
            (
                r.uniform(-200, 1900),
                r.uniform(-100, 1020),
                r.random() * 6.28,
                r.uniform(132, 691),
                r.uniform(4, 21),
            )
            for _ in range(31)
        ]
    )


def petal(bg, x, y, sz, rot, ax, shade, m, blurred):
    k = px(sz * 1.4 + 4)
    i, j = max(0, px(x) - k), max(0, px(y) - k)
    u, v = min(W, px(x) + k), min(H, px(y) + k)
    if i >= u or j >= v:
        return
    xx = (X[j:v, i:u] - x) / sz
    yy = (Y[j:v, i:u] - y) / sz
    a = xx * cos(rot) + yy * sin(rot)
    b = (-xx * sin(rot) + yy * cos(rot) - 0.17 * (1 - a * a)) / ax
    dist = (a * a + b * b * (1 + 0.52 * a + 0.44 * a * a)) ** 0.5 + 0.102 * c.exp(
        -b * b * 25
    ) * clip(-a)
    mask = smooth((1 - dist) * sz / (1.8 + blurred))
    co = mix(
        color("ea626b" if m else "dd6a2e"),
        color("fff5dd" if m else "ffdf83"),
        field(clip(0.5 - 0.33 * a - 0.215 * b + 0.16 * shade)),
    )
    patch = bg[j:v, i:u]
    patch[:] = mix(patch, co, field(mask) * 0.96)


# Low-pass pyramid for veiling glare and the bounced light around the contour.
def diffuse(a, d, r):
    h, w = a.shape[:2]
    small = a.reshape(h // d, d, w // d, d).mean(axis=(1, 3))
    sm = blur(small, SCALE * r / d)
    return cvresize(sm, d)


upsample = c.ElementwiseKernel(
    "raw float32 tex, int32 factor, int32 w, int32 h",
    "float32 dest",
    """
 int y=i/(factor*w), x=i%(factor*w);
 float u=(x+.5f)/factor-.5f,v=(y+.5f)/factor-.5f;
 int x0=floorf(u),y0=floorf(v);
 float fx=u-x0,fy=v-y0;
 int a=max(x0,0),b=min(x0+1,w-1),s=max(y0,0)*w,t=min(y0+1,h-1)*w;
 dest=((1-fx)*tex[s+a]+fx*tex[s+b])*(1-fy)+((1-fx)*tex[t+a]+fx*tex[t+b])*fy;
""",
    "lens_sampler",
)


def cvresize(sm, d):
    return upsample(
        c.ascontiguousarray(sm, dtype="f"), d, sm.shape[1], sm.shape[0], size=H * W
    ).reshape(H, W)


def luma(img):
    return img[:, :, 1] * 0.69 + img[:, :, 0] * 0.09 + img[:, :, 2] * 0.22


def shoulder(a, t):
    # Preserve warm highlights through the additive passes.
    high = c.maximum(a - t, 0)
    return c.minimum(a, t) + (255 - t) * (1 - c.exp(-high / (255 - t)))


def printstock(a, t, m):
    lum = luma(a)
    spec = c.maximum(lum - [171, 193, 176, 167][m], 0)
    near = diffuse(spec, 4, 9)
    far = diffuse(spec, 10, 49)
    # Keep lens diffusion low in the painted chapter.
    a += (
        field((0.088 * near + 0.11 * far) * [1, 0.52, 0.94, 1.11][m])
        * color("ffe1bc")
        / 255
    )
    if m == 3:
        low = field(1 - smooth((lum - 25) / 164))
        a = (a - 80) * 1.055 + 80
        a += low * color("01060b") * 0.68
        a[:, :, 0] *= 0.977
        a[:, :, 2] *= 1.019
    if m == 2:
        a = (a - 112) * 1.054 + 112
        a += field(1 - smooth(lum / 158)) * color("04040d") * 0.785
    if m == 1:
        a = (a - 121) * 1.038 + 121
    if m == 0:
        a *= 1 + 0.010 * sin(13.3 * t) + 0.0055 * sin(18.8 * t)
        a += field(1 - smooth(lum / 98)) * color("0b0103") * 0.32
    a = shoulder(a, [217, 221, 214, 196][m])
    # Dye and paper microtexture stay distinct from moving silver grain.
    a += field(weave * [1.05, 0.53, 0.137, 0.044][m])
    iso = c.roll(grain, (int(t * 24) * 127, int(t * 24) * 303), (0, 1))
    a += field(
        iso * [1.16, 1.07, 1.34, 1.71][m] * (0.34 + 0.66 * clip((270 - lum) / 103))
    )
    return a


def lens(bg, q, m, t, d2):
    a = q[:, :, 3] / 255
    lum = luma(bg)
    shade = clip(1 - lum / 276)
    if m == 3:
        # Cool shadows in deep foliage, isolate the bird against a pool of light.
        bg *= 1 - field(shade) * color("56221e") / 255
        bg += field(shade) * color("00111b") * 0.39
        bg *= field(0.85 + 0.136 * c.exp(-d2 / 464000))
        bg += field(c.exp(-d2 / 217000)) * color("ffe2b5") * 0.067
    if m == 2:
        # Fall off in focus behind the miniature set.
        bg = mix(bg, blur(bg, (5.85 * SCALE, 5.85 * SCALE, 0)), 0.817)
        bg *= 0.925
        bg += field(c.exp(-d2 / 293000)) * color("ffd597") * 0.059
    if m == 0:
        # Soft offset corresponding to the second lamp behind the paper screen.
        bg *= field(1 - 0.19 * c.roll(blur(a, 4 * SCALE), (px(-3), px(5)), (0, 1)))
    if m in [1, 2, 3]:
        aura = diffuse(a, 4, 6.3 if m == 3 else 4.6)
        edge = c.maximum(a - aura, 0)
        refl = clip((lum - 81) / 163) * (0.53 + 0.47 * c.exp(-d2 / 310000))
        q[:, :, :3] += (
            field(edge * refl)
            * color(["ffae7d", "ffeda3", "ffd5a1", "ffdfb5"][m])
            * [0, 0.29, 0.318, 0.463][m]
        )
        if m == 2:
            q[:, :, :3] += (
                field(a * (0.5 + 0.5 * c.cos(0.014 * X - 0.007 * Y + t)))
                * color("ffcd99")
                * 0.014
            )
            az = clip(a - c.roll(a, (px(2), px(1)), (0, 1)))
            q[:, :, :3] += field(blur(az, 1.4 * SCALE) * a) * color("ffc584") * 0.415
    return over(bg, q)


bough, herb, fibres = [
    c.asarray(np.load(s + ".npy")) for s in ["bough", "herb", "fibres"]
]


def lay(bg, layer, x, y, a):
    # Subpixel translation of the two original botanical paintings.
    x *= SCALE
    y *= SCALE
    x0 = int(np.floor(x))
    y0 = int(np.floor(y))
    dx = x - x0
    dy = y - y0
    j0 = max(0, x0 + 1)
    j1 = min(W, x0 + layer.shape[1] - 1)
    i0 = max(0, y0 + 1)
    i1 = min(H, y0 + layer.shape[0] - 1)
    if j1 <= j0 or i1 <= i0:
        return
    b = layer[i0 - y0 - 1 : i1 - y0, j0 - x0 - 1 : j1 - x0].astype("f")
    b = mix(b[1:], b[:-1], dy)
    b = mix(b[:, 1:], b[:, :-1], dx)
    bg[i0:i1, j0:j1] = over(bg[i0:i1, j0:j1], b, a)


def make_sheet():
    fine = noise(24, 576, 924)
    dry = noise(556, 173, 299)
    laid = noise(783, 844, 45)
    pulp = 0.55 * dry + 0.54 * fine + 0.29 * laid + 0.45 * grain
    n = cloudnoise + 0.53 * noise(723, 7, 10) + pulp * 0.23
    xx = c.minimum(X, 1599 - X)
    yy = c.minimum(Y, 899 - Y)
    edge = c.minimum(xx, yy)
    wiggle = noise(312, 13, 16) * 1.01 + noise(814, 46, 91) * 0.4 + 0.38 * pulp
    dist = edge + wiggle
    mat = color("f4ecde") + field(2.4 * n + 1.7 * pulp)
    pt = color("f3e4c9") + field(n * 3.12) + field(dry + pulp) * color("fff6d8") * 0.008
    pt += field(c.exp(-(((X - 793) / 496) ** 2) - ((Y - 386) / 354) ** 2)) * color(
        "0b0d11"
    )
    pt -= field(c.exp(-edge / 66)) * color("122035")
    pt -= field(clip((33 - dist) / 12)) * color("110b08")
    # Dilute rose lake, peach and gamboge on warm sized paper.
    wet = smooth((Y - 58 + n * 44) / 788) * smooth((dist - 30 + 12 * n) / 115)
    pt = mix(pt, color("e47c91") + field(n * 8), field(wet * 0.535))
    pt = mix(
        pt,
        color("facaa2"),
        field(
            0.31 * c.exp(-(((Y - 437) / 245) ** 2)) * smooth((dist - 40 + n * 5) / 85)
        ),
    )
    pt += field(smooth((dist - 83) / 216)) * color("050607")
    pt = mix(pt, mat, field(smooth((21 - dist) / 3)))
    ruled = (
        0.68 * c.exp(-(((dist - 23) / 1.3) ** 2))
        + 0.43 * c.exp(-(((dist - 28) / 0.85) ** 2))
        + 0.28 * c.exp(-(((dist - 33) / 0.83) ** 2))
    )
    pt = mix(pt, color("966a43"), field(ruled))
    for k in range(340):
        g = random.Random(k + 900)
        x = g.randrange(0, 1600)
        y = g.randrange(0, 900)
        s = g.randint(2, 28)
        a = max(0, px(y - s))
        b = min(H, px(y + s))
        j = max(0, px(x - s))
        l = min(W, px(x + s))
        pat = c.hypot(X[a:b, j:l] - x, Y[a:b, j:l] - y) / s
        pt[a:b, j:l] -= field(
            (c.exp(-(pat**2) * 4) + 0.21 * c.exp(-(((pat - 0.68) / 0.102) ** 2)))
            * g.random() ** 2
        ) * color("0b0e11")
    finish = (
        grain * 2.75
        + fine * 2.94
        + laid * 1.41
        + dry * 1.49
        + noise(89, 288, 39) * 1.12
        + 1.05 * c.sin(Y * 1.63 + cloudnoise)
    )
    return pt, field(smooth((dist - 35) / 2.26)), field(finish)


sheet, inside, tooth = make_sheet()


def painting(k):
    t = k / 24
    x, y = story.wood(t)
    art = sheet.copy()
    # Lighter washes at the margins remain legible while the main branch passes.
    lay(
        art,
        herb,
        -2030 + 0.84 * x,
        -137 + min(abs(x) * 0.127, 125),
        0.78 - 0.71 * c.exp(-((x / 884) ** 2)),
    )
    lay(art, bough, x - 224, y - 160, 0.992)
    q = bird(1, k, False)
    art = over(art, q)
    art = mix(sheet, art, inside)
    value = luma(art)
    art = mix(art, blur(art, (0.94, 0.94, 0)), 0.23)
    art = over(art, fibres, 0.275)
    art += tooth * field(0.63 + 0.37 * clip(value / 90))
    art += field(1 - smooth((value - 27) / 154)) * color("060504")
    return art


def draw(m, k, prev=False):
    if m == 1:
        return painting(k)
    # Hold dialogue keys on threes. Fly on twos.
    if m == 2 and 490 <= k < 564:
        k = 490 + ((k - 490) // 6) * 6 + (2 if (k - 490) % 6 >= 3 else 0)
    t = (k if m != 2 else k // 2 * 2) / 24
    f = k if m != 2 else k // 2 * 2
    bx, by, billx, billy, zoom = tracks[m][f]
    amt = story.shower(t) if m != 1 else 0
    perch = story.perch(t)
    sky = story.peak(t, 11.19, 1.79)
    travel = story.travel(t)
    sx = 208 + travel * 29 if m < 3 else 270 + 26 * (travel - 17)
    sy = 173 + 18 * sin(t * 0.85) - 31 * sky
    if m == 1:
        sx = 303 + 148 * sin(t * 0.38 - 2.1)
        sy = 402 - 123 * sky + 52 * sin(t * 1.33)
    dx = X - sx
    dy = Y - sy
    d2 = dx**2 + dy**2
    horizon = field(clip(Y / 802))
    bg = mix(
        color(["e16032", "4354a4", "65bbbf", "9ab369"][m]),
        color(["ffcd72", "ffbe70", "f9dfac", "e5ca8c"][m]),
        horizon,
    )
    bg = bg + field(cloudnoise) * ([2.5, 3, 2, 10][m])
    if m == 1:
        bg = mix(bg, color("fe8884"), 0.79 * field(c.exp(-(((Y - 422) / 262) ** 2))))
        bg += field(c.exp(-(((Y - 617) / 146) ** 2))) * color("ffc16a") * 0.29
    bg = over(bg, scroll(m, 0, t), [0.36, 0.818, 1, 1][m])
    a = field(c.exp(-d2 / 228000))
    bg = mix(
        bg,
        color(["ffd450", "fff3ce", "ffe8b1", "fefaa6"][m]),
        a * [0.82, 0.43, 0.57, 0.213][m],
    )
    sun = field(
        smooth(
            (([162, 128, 97, 100][m]) ** 2 - d2) / [1321, 2284, 1442, 12900][m] + 0.5
        )
    )
    bg = mix(bg, color("fff9cf"), sun * (1 - amt) * [0.94, 0.98, 1, 0.54][m])
    for i in (1, 2, 3, 4):
        opacity = [0.91, 0.77, 0.91, 0.88][m]
        if i == 4:
            opacity *= (1 - 0.93 * sky) * (1 - 0.65 * perch)
            if m == 0 or m == 1:
                opacity *= field(
                    1
                    - (0.57 if m == 0 else 0.36)
                    * c.exp(-(((X - 800) / 516) ** 4) - ((Y - 410) / 420) ** 4)
                )
        if i == 3:
            opacity *= 1 - 0.55 * sky
        bg = over(bg, scroll(m, i, t), opacity)
    bg = weather(bg, t, m, bx, by)
    # crepuscular light and a very soft bloom
    ray = dx / (dy + 1200)
    beams = (0.5 + 0.5 * c.sin(38 * ray - 0.53 * t)) ** 6 * 0.75 + (
        0.5 + 0.5 * c.sin(11 * ray - 0.73 * t)
    ) ** 3
    bg += (
        field(c.exp(-d2 / 416000) * beams)
        * color("ffdf95")
        * [0.059, 0.082, 0.049, 0.112][m]
    )
    bg += a * color("ffbd55") * (1 - amt) * [0.14, 0.115, 0.091, 0.194][m]
    for x, y, ph, sp, sz in petals[m]:
        if sp > 470:
            continue
        fx = (x + sp * (travel + 0.17 * t)) % 2080 - 210
        fy = (y + 66 * sin(t * 2 + ph) + 40 * t + 160) % 1220 - 160
        petal(
            bg,
            fx,
            fy,
            sz * 0.77,
            ph + t * 3,
            0.16 + 0.35 * abs(sin(t * 2 + ph)),
            sin(ph),
            m,
            1 if m != 3 else 8,
        )
    for x, y, ph, sp, sz in petals[m]:
        if sp <= 470:
            continue
        fx = (x + sp * 1.55 * (travel + 0.09 * t)) % 2200 - 280
        fy = (y + 52 * sin(t * 2 + ph) + 60 * t + 150) % 1210 - 150
        sz *= 1 - 0.95 * perch * story.smooth(48, 226, fy) * (
            1 - story.smooth(634, 828, fy)
        )
        sz *= 0.02 + 0.98 * min(
            1, ((fx - billx - 89) ** 2 + (fy - billy - 5) ** 2) / 24300
        )
        petal(
            bg,
            fx,
            fy,
            sz * 1.39,
            ph + t * 2.7,
            0.09 + 0.515 * abs(sin(t * 2 + ph)),
            sin(ph),
            m,
            10 if m != 3 else 19,
        )
    bg = magic(bg, t, m, f, bx, by)
    q = bird(m, k, prev)
    if amt:
        q[:, :, :3] *= 1.0 - amt * 0.033
    bg = lens(bg, q, m, t, d2)
    if m == 3:
        bg += field(c.exp(-d2 / 180000)) * color("ffcf92") * 0.045
    front = scroll(m, 5, t)
    protect = clip(((X - bx) ** 2 + (Y - by) ** 2) / 43200) * clip(
        ((X - billx) ** 2 + (Y - billy) ** 2) / 106000
    )
    bg = over(
        bg,
        front,
        field((0.1 + 0.9 * smooth((c.abs(Y - 450) - 120) / 133)) * protect)
        * (1 - 0.95 * sky)
        * (1 - (0.55 if m == 3 else 0.89) * perch)
        * (0.83 if m < 2 else 1),
    )
    if amt:
        under = (
            story.smooth(19.47, 20.27, t)
            * smooth((Y - 410) / 142)
            * smooth((X - 756) / 224)
            * smooth((1385 - X) / 114)
        )
        bg += field(drizzle(t, 2) * (1 - under)) * color("cde7ff") * amt * 0.33
    # warm backlit dust
    r = random.Random(11)
    for n in range(61 if m != 3 else 30):
        ph = r.random() * 6.28
        v = r.uniform(38, 460)
        x = (r.uniform(0, 1720) + v * (travel + 0.122 * t)) % 1720 - 60
        y = (r.uniform(-60, 1000) + 43 * sin(ph + t * 1.44) - t * 17 + 120) % 1140 - 120
        rad = r.uniform(1, 4.6)
        l = max(0, px(x - 16))
        h = min(W, px(x + 16))
        j = max(0, px(y - 16))
        u = min(H, px(y + 16))
        if h > l and u > j:
            z = ((X[j:u, l:h] - x) ** 2 + (Y[j:u, l:h] - y) ** 2) / (rad**2)
            bright = (
                (1 - amt)
                * (0.31 + 0.27 * sin(ph + t * 2.58))
                * (c.exp(-z * 0.88) + 0.153 * c.exp(-z * 0.08))
            )
            bg[j:u, l:h] += field(bright) * color("fff8ac")
    vign = clip(((X / 1600 - 0.50) ** 2 + (Y / 900 - 0.5) ** 2) * 2)
    bg *= field(1 - vign**1.7 * [0.50, 0.26, 0.345, 0.493][m])
    return printstock(bg, t, m)


def img(bg):
    return c.asnumpy(c.clip(bg + 0.5, 0, 255).astype(c.uint8))
