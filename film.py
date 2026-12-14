from compose import *
from encode import write_movie


def original(k):
    m = (k >= 192) + (k >= 384) + (k >= 624)
    for j, cut in enumerate([192, 384, 624]):
        if j != 1 and cut - 11 <= k <= cut + 10:
            p = (k - cut + 11.5) / 22
            a = draw(j, k)
            b = draw(j + 1, k)
            bx, by = tracks[j][k][:2]
            if j == 1:
                dist = 0.78 * Y + 0.295 * X + cloudnoise * 14
                pos = 1470 * p - 111
            else:
                dist = c.sqrt((X - bx) ** 2 + (Y - by) ** 2) + cloudnoise * 10
                pos = 1754 * p - 94
            alpha = field(smooth((pos - dist + 72) / 144))
            a = mix(a, b, alpha)
            a += (
                field(c.exp(-(((dist - pos) / 58) ** 2)))
                * color(["fff0aa", "d4f6ff", "fffacb"][j])
                * 0.364
            )
            a += color("ffecb5") * (0.073 * sin(p * pi) ** 2)
            break
    else:
        a = draw(m, k)
    a *= min(1, (k + 1) / 13, (864 - k) / 22)
    return img(a)


from handheld import pixel


def frame(k):
    if k < 373:
        return original(k)
    if k >= 587:
        return original(k - 192)
    target = (
        tracks[1][min(k, 395)][:2]
        if k < 409
        else tracks[2][max(372, k - 192)][:2] if k >= 552 else None
    )
    im = (
        c.asarray(pixel(k - 384, target))
        .repeat(H // 180, 0)
        .repeat(W // 320, 1)
        .astype("f")
    )
    if 395 <= k < 565:
        return img(im)
    entering = k < 395
    f = k if entering else k - 192
    a = draw(1, f) if entering else im
    b = im if entering else draw(2, f)
    p = (f - 372.5) / 22
    # A prismatic wave of square cells starts under the butterfly's wing.
    u = (X // 20) * 20 + 10
    v = (Y // 20) * 20 + 10
    d = c.abs(u - 410) + 1.48 * c.abs(v - 375)
    wave = d + 65 * c.sin(u * 1.63 + v * 0.49) * c.cos(v * 6.17)
    pos = -92 + 2260 * p
    weight = field(smooth((pos - wave + 42) / 84))
    out = mix(a, b, weight)
    edge = c.exp(-(((pos - wave) / 89) ** 2))
    out += field(edge * 0.59 + 0.088 * sin(pi * p) ** 2) * color(
        "fff1a2" if entering else "ffefd4"
    )
    return img(out)


if __name__ == "__main__":
    if sys.argv[1:] == ["--compact"]:
        write_movie(frame, "Koyal-viewing-copy.mp4", compact=True)
    elif len(sys.argv) > 1:
        for k in map(int, sys.argv[1:]):
            a = frame(k)
            cv2.imwrite(
                "show%d.jpg" % k,
                cv2.resize(a, (800, 450), interpolation=cv2.INTER_AREA),
            )
    else:
        write_movie(frame)
