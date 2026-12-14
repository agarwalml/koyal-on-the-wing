import bpy as b, sys, math, random, time, os
from math import *
from mathutils import Vector
import numpy as np

args = sys.argv[sys.argv.index("--") + 1 :]
mode = int(args[0])
real = mode == 3
clay = mode == 2
toon = mode == 1
puppet = mode == 0
random.seed(455)
np.random.seed(41)
b.ops.wm.read_factory_settings(use_empty=True)
scene = b.context.scene
scene.render.engine = "CYCLES"
p = b.context.preferences.addons["cycles"].preferences
p.compute_device_type = "CUDA"
p.get_devices()
for d in p.devices:
    d.use = d.type == "CUDA"
scene.cycles.device = "GPU"
scene.cycles.samples = int(os.getenv("SAMPLES", 74 if real else (62 if clay else 8)))
scene.cycles.max_bounces = 4
scene.cycles.diffuse_bounces = 1
scene.cycles.glossy_bounces = 2
scene.cycles.use_denoising = False
scene.render.use_persistent_data = True
scene.render.film_transparent = True
scene.render.resolution_x = 3840
scene.render.resolution_y = 2160
scene.render.resolution_percentage = int(os.getenv("RES", "100"))
scene.render.image_settings.color_mode = "RGBA"
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.compression = 12
scene.view_settings.view_transform = "Standard" if toon or puppet else "AgX"
if clay:
    scene.view_settings.look = "AgX - Medium High Contrast"
scene.world = b.data.worlds.new("morning")
scene.world.use_nodes = True
scene.world.node_tree.nodes["Background"].inputs[0].default_value = (
    0.263,
    0.395,
    0.613,
    1,
)
scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.55


def link(name, dat):
    a = b.data.objects.new(name, dat)
    scene.collection.objects.link(a)
    return a


def aim(a, t=(0, 0, 0)):
    a.rotation_euler = (Vector(t) - a.location).to_track_quat("-Z", "Y").to_euler()


camera = link("tracking", b.data.cameras.new("lens"))
scene.camera = camera
camera.data.type = "ORTHO"


def light(x, y, z, w, size, col):
    l = b.data.lights.new("softbox", "AREA")
    l.energy = w
    l.shape = "DISK"
    l.size = size
    l.color = col
    a = link("softbox", l)
    a.location = (x, y, z)
    aim(a)


light(-5, -3, 5, 435 if real else 549, 3.6, (1, 0.85, 0.65))
(
    light(-1, 3, 4, 1050, 3, (1, 0.69, 0.36))
    if not real
    else light(1.6, 3.6, 4.1, 778, 3.45, (0.68, 0.81, 0.96))
)
if clay:
    light(-4, -4, 1, 304, 3, (1, 0.69, 0.41))
if real:
    light(-1.3, -4.5, 3, 136, 2, (0.48, 0.66, 0.83))
light(3, -2.5, 3, 286, 4, (0.62, 0.72, 0.89))
if real or clay:
    light(-4.8, 1.3, 2.75, 487, 1.39, (1, 0.67, 0.331))
    light(-4, -3, -1.5, 85, 3, (1, 0.66, 0.51))


def rgb(h):
    return tuple(
        ((int(h[i : i + 2], 16) / 255 + 0.055) / 1.055) ** 2.4 for i in (0, 2, 4)
    ) + (1,)


def mat(h, rough=0.5, shine=0.25, grain=0, lit=False, feather=False):
    m = b.data.materials.new(h)
    m.use_nodes = True
    n = m.node_tree.nodes
    conn = m.node_tree.links.new

    def node(typ):
        return n.new("ShaderNode" + typ)

    bs = n.get("Principled BSDF")
    if puppet and not lit:
        h = "28172a"
    if toon or puppet or lit:
        sh = node("Emission")
        conn(sh.outputs[0], n.get("Material Output").inputs[0])
        sh.inputs[0].default_value = rgb(h)
        if toon and not lit:
            dot = node("VectorMath")
            dot.operation = "DOT_PRODUCT"
            dot.inputs[1].default_value = (-0.47, -0.33, 0.81)
            conn(node("NewGeometry").outputs[1], dot.inputs[0])
            ramp = node("ValToRGB")
            rc = ramp.color_ramp
            rc.interpolation = "CONSTANT"
            rc.elements[0].color = tuple(c * 0.57 for c in rgb(h)[:3]) + (1,)
            rc.elements[1].position = 0.18
            rc.elements[1].color = rgb(h)
            rc.elements.new(0.707).color = tuple(
                c * 1.61 + 0.021 for c in rgb(h)[:3]
            ) + (1,)
            conn(dot.outputs[1], ramp.inputs[0])
            conn(ramp.outputs[0], sh.inputs[0])
        return m
    bs.inputs["Base Color"].default_value = rgb(h)
    bs.inputs["Roughness"].default_value = rough
    bs.inputs["Specular IOR Level"].default_value = shine
    if real and feather:
        bs.inputs["Metallic"].default_value = 0.184
        bs.inputs["Coat Weight"].default_value = 0.104
        bs.inputs["Coat Roughness"].default_value = 0.457
        bs.inputs["Coat Tint"].default_value = (0.43, 0.59, 0.72, 1)
    if grain:
        noise = node("TexNoise")
        noise.inputs["Scale"].default_value = grain
        noise.inputs["Detail"].default_value = 3
        conn(node("TexCoord").outputs["Object"], noise.inputs[0])
        bump = node("Bump")
        bump.inputs["Strength"].default_value = 0.463 if clay else 0.22
        bump.inputs["Distance"].default_value = 0.019 if clay else 0.002
        conn(noise.outputs[0], bump.inputs["Height"])
        conn(bump.outputs[0], bs.inputs["Normal"])
    # Layered physical microstructure. Tie grooves to generated texture space.
    if clay and feather:
        co = node("TexCoord")
        wave = node("TexWave")
        wave.wave_type = "RINGS"
        wave.rings_direction = "Y"
        wave.inputs["Scale"].default_value = 8.25
        wave.inputs["Distortion"].default_value = 5.3
        wave.inputs["Detail Scale"].default_value = 0.85
        conn(co.outputs["Generated"], wave.inputs["Vector"])
        pat = node("Bump")
        pat.inputs["Strength"].default_value = 0.144
        pat.inputs["Distance"].default_value = 0.008
        conn(wave.outputs[0], pat.inputs["Height"])
        conn(bump.outputs[0], pat.inputs["Normal"])
        conn(pat.outputs[0], bs.inputs["Normal"])
        # Thumb pressure and slight colour marbling in the plasticine.
        low = node("TexNoise")
        low.inputs["Scale"].default_value = 6.4
        low.inputs["Detail"].default_value = 2.4
        conn(co.outputs["Object"], low.inputs["Vector"])
        cr = node("ValToRGB")
        c0 = cr.color_ramp
        for entry, k in zip(c0.elements, [0.51, 1.44]):
            entry.color = tuple(v * k for v in rgb(h)[:3]) + (1,)
        conn(low.outputs[0], cr.inputs[0])
        conn(cr.outputs[0], bs.inputs["Base Color"])
        bp = node("Bump")
        bp.inputs["Strength"].default_value = 0.37
        bp.inputs["Distance"].default_value = 0.034
        conn(low.outputs[0], bp.inputs["Height"])
        conn(pat.outputs[0], bp.inputs["Normal"])
        conn(bp.outputs[0], bs.inputs["Normal"])
    if (real or clay) and h in [
        "63403a",
        "503525",
        "735434",
        "424051",
        "709931",
        "42824b",
        "8eb847",
        "a3bd49",
    ]:
        co = node("TexCoord")
        scale = node("VectorMath")
        scale.operation = "MULTIPLY"
        scale.inputs[1].default_value = (
            (6, 27, 27) if h in ["503525", "63403a"] else (14, 17, 18)
        )
        conn(co.outputs["Object"], scale.inputs[0])
        fleck = node("TexNoise")
        fleck.inputs["Scale"].default_value = 1.1
        fleck.inputs["Detail"].default_value = 6
        fleck.inputs["Roughness"].default_value = 0.73
        fleck.inputs["Distortion"].default_value = 0.29
        conn(scale.outputs[0], fleck.inputs[0])
        ramp = node("ValToRGB")
        pal = ramp.color_ramp
        pal.elements[0].position = 0.264
        pal.elements[0].color = tuple(u * 0.24 for u in rgb(h)[:3]) + (1,)
        pal.elements[1].position = 0.748
        pal.elements[1].color = tuple(min(u * 2.36 + 0.027, 1) for u in rgb(h)[:3]) + (
            1,
        )
        conn(fleck.outputs[0], ramp.inputs[0])
        conn(ramp.outputs[0], bs.inputs["Base Color"])
        pat = node("Bump")
        pat.inputs["Strength"].default_value = 0.61
        pat.inputs["Distance"].default_value = (
            0.056 if h in ["503525", "63403a"] else 0.009
        )
        conn(fleck.outputs[0], pat.inputs["Height"])
        conn(bump.outputs[0], pat.inputs["Normal"])
        conn(pat.outputs[0], bs.inputs["Normal"])
    if real and feather:
        bs.inputs["Sheen Weight"].default_value = 0.055
        bs.inputs["Sheen Tint"].default_value = (0.22, 0.28, 0.39, 1)
        bs.inputs["Sheen Roughness"].default_value = 0.39
    return m


def plum(h):
    return mat(
        h,
        0.55 if real else 0.62,
        0.183 if real else 0.174,
        90 if real else 24,
        feather=True,
    )


bodymat = plum(
    "0d1015" if real else "10152c" if toon else "191a22" if clay else "293862"
)
wingmat = [
    plum(h)
    for h in (
        ["0b0e13", "10141c", "141b24", "0b0e16", "0d1117"]
        if real
        else (
            ["14151c", "21232c", "383c43", "1b1e24", "21242a"]
            if clay
            else ["243457", "354f72", "4e738a", "131c38", "1c2845"]
        )
    )
]
ink = mat("0b1021", 0.25, 0.18)
eye = mat("0e0b13", 0.13, 0.42)
red = mat(
    "f7380d" if real else "f42833" if toon or clay else "ed3544", 0.27, 0.26, lit=puppet
)
coral = mat("ff8466", 0.23, 0.2, lit=puppet)
glint = mat("fff9e9", lit=True)
ivory = mat(
    "e1e6d9" if real else "f5cc86" if clay else "eef0ce", 0.39, 0.3, 24 if clay else 0
)
lower = mat("c1beb5" if real else "d5934b" if clay else "c9c5aa", 0.5, 0.25)
pink = mat("ff8691", 0.6, 0.23, 22)
amber = mat("ff9e32", lit=True)


def group(parent=None, loc=(0, 0, 0)):
    a = link("Rig", None)
    a.parent = parent
    a.location = loc
    return a


rig = group()
head = group(rig)
tail = group(rig, (0.58, 0, -0.07))


def mesh(name, parent, mat, vs, fs):
    d = b.data.meshes.new(name)
    d.from_pydata(vs, [], fs)
    d.update()
    d.materials.append(mat)
    d.polygons.foreach_set("use_smooth", np.ones(len(fs), dtype=bool))
    a = link(name, d)
    a.parent = parent
    return a


def sphere(p, loc, size, m, ang=0, k=32):
    b.ops.mesh.primitive_uv_sphere_add(segments=k, ring_count=k // 2)
    a = b.context.object
    a.parent = p
    a.location = loc
    a.scale = size
    a.rotation_euler[1] = ang
    a.data.materials.append(m)
    for f in a.data.polygons:
        f.use_smooth = True
    return a


def tube(p, pts, r, m):
    d = b.data.curves.new("stroke", "CURVE")
    d.dimensions = "3D"
    d.bevel_depth = r
    d.bevel_resolution = 2
    s = d.splines.new("POLY")
    s.points.add(len(pts) - 1)
    for q, v in zip(s.points, pts):
        q.co = (*v[:3], 1)
        q.radius = v[3] if len(v) > 3 else 1
    a = link("stroke", d)
    a.parent = p
    d.materials.append(m)
    return a


def grid(n, k, closed=True):
    return [
        (j * k + i, j * k + (i + 1) % k, (j + 1) * k + (i + 1) % k, (j + 1) * k + i)
        for j in range(n - 1)
        for i in range(k - (not closed))
    ]


def loft(p, rows, m, k=48, sub=2):
    v = [
        (x, y + ry * cos(a * 2 * pi / k), z + rz * sin(a * 2 * pi / k))
        for x, y, z, ry, rz in rows
        for a in range(k)
    ]
    a = mesh("form", p, m, v, grid(len(rows), k))
    if sub:
        s = a.modifiers.new("Soft", "SUBSURF")
        s.levels = s.render_levels = sub
    return a


# Hood and crescent bib echo the handheld sprite.
if toon or clay:
    slate = plum("3b526e" if toon else "394a64")
    silver = plum("8db7ba" if toon else "88a8ae")
    bib = plum("6788a1" if toon else "545755")
# Cross sections follow the skull from the lore, through the crown into the mantle.
# Top and bottom advance at different rates to taper the throat under the eye.
hx = -1.007 if real else -0.939 if clay else -1.065
hz = 0.257 if real else 0.272 if clay else 0.242
head.location = (hx, 0, hz)
F = 1.05 if real else 1.425 if clay else 1.087
R = 0.212 * F
# upper x, z, lower x,z, half width
sk = np.array(
    [
        [-0.377, 0.052, -0.377, 0.049, 0.004],
        [-0.349, 0.095, -0.346, -0.013, 0.085],
        [-0.30, 0.124, -0.301, -0.071, 0.138],
        [-0.234, 0.163, -0.242, -0.112, 0.179],
        [-0.131, 0.199, -0.197, -0.146, 0.211],
        [-0.026, 0.219, -0.157, -0.171, 0.222],
        [0.104, 0.205, -0.105, -0.206, 0.236],
        [0.228, 0.143, -0.085, -0.259, 0.236],
    ]
)
sk[:, [1, 3, 4]] *= F
# A slim throat widens toward the long pectoralis.
trunk = np.array(
    [
        [-0.765, 0.413, -0.775, -0.172, 0.288],
        [-0.518, 0.458, -0.558, -0.385, 0.413],
        [-0.106, 0.449, -0.138, -0.467, 0.465],
        [0.30, 0.344, 0.31, -0.397, 0.401],
        [0.70, 0.202, 0.70, -0.309, 0.274],
        [1.16, -0.026, 1.185, -0.183, 0.085],
        [1.369, -0.133, 1.369, -0.134, 0.002],
    ]
)
if real:
    trunk[:, [1, 3]] *= 0.947
    trunk[:4, 2] -= [0.012, 0.028, 0.013, 0]
    trunk[:3, 3] -= [0.026, 0.013, 0.009]
    trunk[:, 4] *= 0.94
if not real:
    trunk[:, [1, 3, 4]] *= 1.086


def sections(rows, phi):
    s = np.sin(phi)[None, :]
    c = np.cos(phi)[None, :]
    a, b, d, e, w = rows.T[:, :, None]
    return np.stack(
        [0.5 * (a + d + (a - d) * s), w * c, 0.5 * (b + e + (b - e) * s)], axis=-1
    )


if clay:
    # The miniature has a separately moulded swivel head.
    rows = [
        (-1.03, 0, 0.162, 0.002, 0.002),
        (-0.927, 0, 0.147, 0.194, 0.191),
        (-0.756, 0, 0.115, 0.357, 0.342),
        (-0.54, 0, 0.074, 0.522, 0.509),
        (-0.28, 0, 0.034, 0.619, 0.61),
        (0.036, 0, 0, 0.625, 0.593),
        (0.358, 0, -0.024, 0.493, 0.473),
        (0.665, 0, -0.067, 0.271, 0.25),
        (0.966, 0, -0.103, 0.144, 0.115),
        (1.22, 0, -0.135, 0.005, 0.005),
    ]
    rows = [(x, y, z, ry * 0.815, rz * 0.796) for x, y, z, ry, rz in rows]
    loft(rig, rows, bodymat)
    head.scale = (0.89, 0.87, 0.848)
    skull = [
        (-0.413, 0, 0, 0.002, 0.004),
        (-0.38, 0, 0.015, 0.124, 0.119),
        (-0.298, 0, 0.026, 0.226, 0.212),
        (-0.208, 0, 0.036, 0.287, 0.27),
        (-0.111, 0, 0.037, 0.322, 0.303),
        (0.032, 0, 0.022, 0.348, 0.324),
        (0.177, 0, 0.001, 0.316, 0.302),
        (0.298, 0, -0.027, 0.224, 0.213),
        (0.376, 0, -0.069, 0.139, 0.134),
        (0.419, 0, -0.09, 0.002, 0.001),
    ]
    capmodel = loft(head, skull, bodymat, 64)

    # Applied clay scrolls, following the brow and breast.
    def inlay(par, rows, i0, i1, fn, mat, h):
        vs = []
        nu = 41
        nv = 17
        for f in np.linspace(0, 1, nu):
            v = i0 + f * (i1 - i0)
            i = int(v)
            p = v - i
            a, b, c, d = np.array(rows[i - 1 : i + 3])
            x, y, z, ry, rz = (
                (1 - p) ** 3 * a
                + (3 * p**3 - 6 * p * p + 4) * b
                + (-3 * p**3 + 3 * p * p + 3 * p + 1) * c
                + p**3 * d
            ) / 6
            mid, span = fn(f)
            for u in np.linspace(-1, 1, nv):
                th = mid + span * u
                lift = h * sin(pi * f) ** 0.48 * (1 - u**2) ** 0.5 - 0.0014
                vs.append((x, y + (ry + lift) * cos(th), z + (rz + lift) * sin(th)))
        mesh("rolled clay", par, mat, vs, grid(nu, nv, False))

    inlay(
        rig,
        rows,
        2.17,
        5.11,
        lambda f: (4.034 + 0.28 * f, 0.52 * sin(pi * f) ** 0.62),
        bib,
        0.021,
    )
else:
    # Continuous flexing skin. The same B-spline field drives contour feathers.
    K = 148 if toon else 76
    phi = np.arange(K) * 2 * pi / K
    cap = sections(sk, phi)
    skinbase = sections(trunk, phi)
    base_tip = np.array([1.303, 0, -0.112])

    def spline(t):
        i = np.clip(t.astype(int), 0, len(sk) + len(trunk) - 4)
        u = t - i
        weights = (
            np.array(
                [
                    (1 - u) ** 3,
                    3 * u**3 - 6 * u * u + 4,
                    -3 * u**3 + 3 * u * u + 3 * u + 1,
                    u**3,
                ]
            ).T
            / 6
        )
        return i[:, None] + np.arange(4), weights

    def evalskin(data, spec):
        ii, w = spec
        return np.einsum("ij,ijkl->ikl", w, data[ii])

    ns = 203 if toon else 113
    spec = spline(np.linspace(0, 12, ns))
    skin = mesh("Mantle", rig, bodymat, np.zeros((ns * K, 3)), grid(ns, K)).data
    if toon:
        for m in [slate, bib, silver]:
            skin.materials.append(m)
        tag = []
        for j in range(ns - 1):
            v = (j + 0.5) * 12 / (ns - 1)
            for i in range(K):
                th = (i + 0.5) * 2 * pi / K
                dv = abs(th - pi / 2)
                ma = 0
                if 0.12 < v < 5.54 and dv < 0.92 * sin(pi * (v - 0.12) / 5.42) ** 0.45:
                    ma = 1
                if (
                    0.75 < v < 3.51
                    and abs(dv - 0.495 + 0.081 * cos(v * 2))
                    < 0.132 * sin(pi * (v - 0.75) / 2.76) ** 0.5
                ):
                    ma = 3
                a = abs(th - 3.77)
                if a < 0.564 and 6.26 - 0.98 * a < v < 7.72 - 2.7 * a:
                    ma = 2
                if a < 0.488 and 6.28 - 1.10 * a < v < 6.54 - 1.16 * a:
                    ma = 3
                tag.append(ma)
        skin.polygons.foreach_set("material_index", np.array(tag, dtype=np.int32))
    if real:
        # Smooth, overlapping lanceolate barbs, finer and shorter around the face.
        g = np.random.default_rng(81)
        N = 12100
        u = g.uniform(0.85, 9.66, N)
        th = g.uniform(0, 2 * pi, N)
        sel = ~((u < 4.24) & (np.abs(th - 2.87) < 0.302))
        u, th = u[sel], th[sel]
        N = len(u)
        step = np.repeat(np.linspace(0, 1, 6), 5)[None, :]
        rib = np.tile(np.linspace(-1, 1, 5), 6)[None, :]
        small = np.clip((u - 4) / 3, 0, 1)
        wispy = g.random(N) < 0.665
        leng = g.uniform(0.533, 0.902, N) * np.where(wispy, 0.652, 1)
        collar = np.exp(-(((u - 5.74) / 2.145) ** 2))
        width = (
            g.uniform(0.044, 0.086, N)
            * (1 + 0.22 * small)
            * np.where(wispy, 0.115, 1.0)
        )
        v = u[:, None] + step * leng[:, None]
        ang = (
            th[:, None]
            + rib * width[:, None] * np.sin(step * pi * 0.90 + 0.308) ** 0.76
            + step * g.uniform(-0.113, 0.113, N)[:, None]
        )
        delta = (
            (
                g.uniform(0.003, 0.012, N)
                * (1 + 0.36 * small + 0.63 * collar)
                * np.where(wispy, 2.04, 1.0)
            )[:, None]
            * step**1.4
            - 0.015 * (1 - step) ** 3
            - 0.0042 * rib**2
        )
        # Use a precalculated table of ring and angular interpolation coefficients.
        x = v.ravel() * (ns - 1) / 12
        y = ang.ravel() * K / (2 * pi)
        si = np.floor(x).astype(int)
        sj = np.floor(y).astype(int)
        fu = (x - si)[:, None]
        fv = (y - sj)[:, None]
        flat = si * K + sj % K
        nextj = si * K + (sj + 1) % K
        ff = (np.arange(N) * 30)[:, None] + np.array(
            [i * 5 + j for i in range(5) for j in range(4)]
        )[None, :]
        faces = np.stack([ff, ff + 1, ff + 6, ff + 5], axis=-1).reshape(-1, 4)
        palette = [
            plum(h)
            for h in ["0c1017", "0d1015", "0a0e13", "151923", "10151c", "141c26"]
        ]
        fil = mesh("silk feathers", rig, palette[0], np.zeros((N * 30, 3)), faces).data
        for m in palette[1:]:
            fil.materials.append(m)
        shades = g.integers(0, len(palette), N)
        shades[u < 5] %= 3
        fil.polygons.foreach_set(
            "material_index", np.repeat(shades, 20).astype(np.int32)
        )

    def neck(K=K):
        rings = np.concatenate(
            (
                cap @ np.array(head.rotation_euler.to_matrix()).T
                + np.array(head.location),
                skinbase,
            )
        )
        surface = evalskin(rings, spec)
        # Sloping the rump into the rectrices keeps the flight silhouette continuous.
        surface[-8:] = surface[-8:] + (np.linspace(0, 1, 8) ** 2)[:, None, None] * (
            base_tip - surface[-8:]
        )
        skin.vertices.foreach_set("co", surface.astype("f").ravel())
        skin.update()
        if real:
            du = np.gradient(surface, axis=0)
            dv = np.roll(surface, -1, axis=1) - np.roll(surface, 1, axis=1)
            nl = np.cross(dv, du)
            nl /= np.maximum(np.linalg.norm(nl, axis=-1, keepdims=True), 1e-6)

            def interp(arr):
                a = arr.reshape(-1, 3)
                return (a[flat] * (1 - fv) + a[nextj] * fv) * (1 - fu) + (
                    a[flat + K] * (1 - fv) + a[nextj + K] * fv
                ) * fu

            points = interp(surface) + interp(nl) * delta.reshape(-1, 1)
            fil.vertices.foreach_set("co", points.astype("f").ravel())
            fil.update()


# Dark orbital feathers, a narrow red iris and a glass cornea set into the face.
es = 0.055 if real else 0.109 if clay else 0.075
face = group(
    head, (-0.137, -(0.301 if clay else 0.206 * F), (0.044 if clay else 0.055) * F)
)
face.rotation_euler = (-0.188, 0, -0.26)
blink = group(face)
if clay:
    porcelain = mat("fff1cf", 0.51, 0.157, 47)
    sphere(blink, (0, 0.003, 0), (es * 1.194, es * 0.416, es * 1.20), porcelain, k=48)
    sphere(
        blink,
        (-es * 0.067, -0.036, 0.003),
        (es * 0.836, es * 0.276, es * 0.863),
        mat("823330", 0.27, 0.21),
        k=48,
    )
    pupil = sphere(
        blink,
        (-es * 0.09, -0.059, 0.004),
        (es * 0.715, es * 0.195, es * 0.742),
        eye,
        k=48,
    )
    sphere(
        blink, (-es * 0.317, -0.077, es * 0.392), (es * 0.16, 0.006, es * 0.16), glint
    )
    sphere(blink, (es * 0.19, -0.079, -es * 0.16), (0.007, 0.003, 0.007), glint)
else:
    sphere(blink, (0, 0.004, 0), (es * 1.17, es * 0.31, es * 1.13), ink, k=48)
    sphere(blink, (0, -0.006, 0), (es, es * 0.32, es * 0.975), red, k=48)
    pupil = sphere(
        blink,
        (-es * 0.075, -0.006 - 0.248 * es, 0.052 * es),
        (es * (0.574 if real else 0.724), es * 0.147, es * (0.591 if real else 0.75)),
        eye,
        k=48,
    )
    sphere(
        blink,
        (-es * 0.31, -0.006 - 0.396 * es, es * 0.352),
        (es * 0.15, es * 0.053, es * 0.146),
        glint,
    )
    if not real:
        sphere(
            blink,
            (es * 0.19, -0.006 - 0.395 * es, -es * 0.18),
            (es * 0.067, es * 0.034, es * 0.068),
            glint,
        )
# Two overlapping, swept, tapered crown feathers
crests = []
quills = [
    plum(v)
    for v in (
        ["121d30", "0f1a2b", "14223a"]
        if real
        else (
            ["24272d", "3e4143", "162840"]
            if clay or toon
            else ["1c375f", "28487a", "192d51"]
        )
    )
]
for i, (le, hi, side) in enumerate([(0.193, 0.083, 0.015), (0.247, 0.062, -0.015)]):
    cr = group(head, (-R * 0.19, side, R * (0.91 if clay else 0.764)))
    crests.append(cr)
    k = 0.67 if real else 1.025 if clay else 0.905

    def crownrow(t):
        a = sin(t * pi * 0.96) ** 0.72
        z = hi * (t + 0.185 * sin(2 * pi * t)) + 0.027 * sin(pi * t)
        return (
            le * t * k,
            side * t,
            z * k,
            0.001 + 0.055 * a * k,
            0.001 + (0.036 - i * 0.006) * a * k,
        )

    rowsc = [crownrow(t) for t in np.linspace(0, 0.998, 16)]
    rowsc.append((le * k, side, hi * k, 0.0001, 0.0001))
    loft(cr, rowsc, quills[i], 12, 1)
    if toon:
        tube(
            cr,
            [
                (x, y - ry, z + 0.006, sin(pi * j / 16))
                for j, (x, y, z, ry, rz) in enumerate(rowsc)
            ],
            0.005 if real else 0.009,
            wingmat[2],
        )
# Sculpted mandibles. Long gently curved culmen, broad root, tucked gape.
bill = group(head, (-0.202, 0, -0.045 if clay else -0.029))
L = 0.438 if real else 0.494 if clay else 0.419


def shape(u):
    z = -0.022 + 0.074 * sin(pi * u * 0.796) - 0.028 * u**6
    w = 0.18 * (1 - u) ** 0.63 * (1 - 0.59 * u)
    h = 0.115 * (1 - u) ** 0.60 * (1 + 0.22 * u)
    if clay:
        return z * 1.12, w * 1.205, h * 1.347
    return z, w, h


jaw = group(bill)
if clay:
    # Rolled clay wedges, gently compressed where the jaws meet.
    upper = mat("f5bd73", 0.61, 0.225, 37, feather=True)
    lowerclay = mat("dfa05e", 0.64, 0.19, 35, feather=True)
    for top in [True, False]:
        pts = []
        length = L if top else L * 0.94
        for u in 0.5 - 0.5 * np.cos(np.linspace(0.001, pi - 0.001, 53)):
            w = 0.21 * (sin(pi * u) ** 0.454) * (1.20 - 0.626 * u)
            h = (
                0.158
                * (sin(pi * u) ** 0.442)
                * (1.135 - 0.436 * u)
                * (1 if top else 0.667)
            )
            z = 0.012 + 0.026 * sin(pi * u * 0.88) - 0.014 * u**4
            for a in np.arange(52) * 2 * pi / 52:
                b0 = sin(a) * (1 if top else -1)
                y = w * (1 + 0.022 * sin(a * 4 + u * 2)) * cos(a)
                Z = z + (1 if top else -1) * (
                    0.003 + h * (0.117 + max(0, b0) ** 0.91 + min(0, b0) * 0.115)
                )
                pts.append((-length * u, y, Z))
        mesh(
            "pinched clay",
            bill if top else jaw,
            upper if top else lowerclay,
            pts,
            [q[::-1] for q in grid(53, 52)],
        )
    for side in [-1, 1]:
        sphere(
            bill,
            (-0.207, side * 0.149, 0.137),
            (0.021, 0.013, 0.015),
            mat("925e34", 0.75, 0.1),
            0.16,
        )
else:
    for top in (True, False):
        v = []
        N = 44
        K = 40
        for u in np.linspace(0.999, 0, N):
            z, w, h = shape(u)
            for th in np.linspace(0, 2 * pi, K, endpoint=False):
                flap = sin(th)
                v.append(
                    (
                        -L * u * (1 if top else 0.981),
                        w * cos(th) * (1 if top else 0.97),
                        z
                        + (
                            h * max(0, flap)
                            if top
                            else -0.001 + h * 0.47 * min(0, flap)
                        ),
                    )
                )
        a = mesh("bill", bill if top else jaw, ivory if top else lower, v, grid(N, K))
    for side in (-1, 1):
        tube(
            bill,
            [
                (-L * u, side * shape(u)[1], shape(u)[0] - 0.001, 1 - u**4)
                for u in np.linspace(0.07, 0.989, 48)
            ],
            0.0045 if real else 0.0065,
            ink,
        )
        sphere(
            bill,
            (-0.163, side * shape(0.374)[1] * 0.886, shape(0.374)[0] + 0.044),
            (0.019, 0.009, 0.012),
            ink,
            0.07,
        )
# Tail fan
for j in range(-4, 5, 2 if clay else 1):
    u = j / 4
    le = (2.36 if real else 1.77 if clay else 2.16) - (0.40 if real else 0.46) * u * u
    a = loft(
        tail,
        [
            (0, 0, 0, 0.02, 0.02),
            (
                0.42,
                0.047 * u,
                0.012 - 0.024 * u * u,
                0.151 if clay else 0.111,
                0.101 if clay else 0.077,
            ),
            (
                le * 0.82,
                u * 0.29,
                -0.013 - 0.055 * u * u,
                0.159 if clay else 0.119,
                0.083 if clay else 0.051,
            ),
            (le - 0.03, 0.31 * u, -0.051 - 0.077 * u * u, 0.088, 0.035),
            (le, 0.313 * u, -0.052 - 0.077 * u * u, 0.001, 0.002),
        ],
        wingmat[(j + 4) % 5],
        16,
        1,
    )
# Wings in a horizontal rest pose: x chord, s span, h thickness
parts = []


def wingpart(sides, m, v, f):
    for side in sides:
        a = mesh("flight", rig, m, v, f if side == 1 else [x[::-1] for x in f])
        parts.append((side, a.data, np.array(v)))


both = [1, -1]


def feather(start, end, w, h, m, bow=0.04):
    axes = np.array(end) - start
    dx, ds, dz = axes
    norm = np.array([ds, -dx, 0]) / hypot(ds, dx)
    n = 20
    k = 16
    vs = []
    for u in np.linspace(0, 1, n):
        r = (
            (sin(pi * (u * 0.89 + 0.095)) ** 0.36)
            * (1 - u**13) ** 0.42
            * min(1, (u / 0.21) ** 0.47)
        )
        center = (
            np.array(start)
            + axes * u
            + np.array([-bow * sin(pi * u), 0, -0.055 * u**3])
        )
        for a in np.linspace(0, 2 * pi, k, endpoint=False):
            vs.append(
                tuple(
                    center
                    + norm * (r * w * cos(a))
                    + np.array(
                        [
                            0,
                            0,
                            h * r * sin(a)
                            - 0.014 * r * cos(a) ** 2
                            + 0.024 * r * cos(a),
                        ]
                    )
                )
            )
    wingpart(both, m, vs, grid(n, k))


def curvedline(start, end, bend, width, m):
    v = []
    for u in np.linspace(0, 1, 23):
        p = np.array(start) * (1 - u) + np.array(end) * u + np.array(bend) * sin(pi * u)
        for j in [-1, 1]:
            v.append(tuple(p + np.array([width * j * (sin(pi * u) ** 0.55), 0, 0])))
    wingpart(both, m, v, grid(23, 2, False))


# wing muscle and coverts
v = []
sections = [
    (0.155, -0.4, 0.24, 0.03),
    (0.32, -0.54, 0.527, 0.162),
    (0.58, -0.475, 0.64, 0.138),
    (0.856, -0.386, 0.69, 0.11),
    (1.2, -0.467, 0.63, 0.09),
    (1.47, -0.47, 0.455, 0.071),
    (1.73, -0.351, 0.32, 0.055),
    (1.93, -0.183, 0.208, 0.045),
    (2.12, 0.066, 0.101, 0.01),
]
for s, x, X, h in sections:
    for a in np.linspace(0, pi * 2, 36, endpoint=False):
        v.append(((x + X) / 2 + (X - x) / 2 * cos(a), s, -h * sin(a) + 0.056))
if real or toon:
    v = [(x, s, (h - 0.056) * 0.745 + 0.056) for x, s, h in v]
if not clay:
    wingpart(both, wingmat[0], v, grid(len(sections), 36))
ends = [
    (-0.002, 2.54),
    (0.195, 2.745),
    (0.43, 2.824),
    (0.658, 2.793),
    (0.844, 2.655),
    (0.984, 2.50),
    (1.071, 2.317),
    (1.112, 2.139),
    (1.131, 1.945),
    (1.126, 1.765),
]
ends += [(1.106 - 0.275 * t * t, 1.612 - 1.22 * t) for t in np.linspace(0, 1, 10)]
for i, (x, s) in enumerate(ends if not clay else []):
    frac = i / 19
    start = (
        (-0.375 + i * 0.056, 1.49 - i * 0.024, 0.048 - i * 0.0032)
        if i < 10
        else (-0.075, 1.25 - (i - 10) * 0.104, 0.017 - i * 0.0011)
    )
    end = (x, s, -0.012 - i * 0.004)
    feather(
        start,
        end,
        (0.122 if i < 7 else 0.146) * (0.91 if real else 1.1),
        0.046 if clay else 0.024,
        wingmat[[0, 1, 3, 4][i % 4]],
        0.089 if i < 11 else 0.032,
    )
    if puppet or toon or real:
        for sign in [-1, 1]:
            off = np.array([0, 0, sign * 0.032])
            curvedline(
                np.array(start) * 0.57 + np.array(end) * 0.43 + off,
                np.array(end) * 0.949
                + np.array(start) * 0.051
                + off
                + np.array([0, 0, -0.052]),
                [-0.029, 0, 0.017],
                0.012 if puppet else 0.005,
                amber if puppet else (ink if toon else wingmat[2]),
            )
for sign in ([] if clay else [-1, 1]):
    for j in range(3):
        N = 12 - j
        for i in range(N):
            t = i / (N - 1)
            s = 1.62 - 1.31 * t - j * 0.037
            x = -0.33 + 0.068 * sin(5 * t)
            x2 = 0.248 + 0.479 * sin(2.57 * t) - j * 0.23
            s2 = s + (0.69 - j * 0.194) * (1 - t) ** 2 - 0.032 * t
            z = 0.051 + sign * (
                0.055
                + 0.033 * t
                + j * 0.033
                + (0.045 + 0.035 * t if real or toon else 0)
            )
            feather(
                (x, s, z * (0.74 if real or toon else 0.49)),
                (x2, s2, z + sign * 0.016),
                0.175 - j * 0.01,
                0.064 if clay else 0.038,
                wingmat[[1, 0, 2, 1, 0][(i + j) % 5]],
                0.042,
            )
if real:
    for j in range(3):
        for i in range(10):
            v = i / 10
            x = -0.455 + 0.103 * j - 0.043 * sin(v * pi)
            y = 0.27 + 0.119 * i
            z = 0.202 + 0.053 * sin(v * pi + 0.17) - 0.014 * j
            feather(
                (x, y, z - 0.087),
                (x + 0.197 + 0.072 * j, y + 0.198 + 0.041 * j, z + 0.053 - 0.012 * j),
                0.096,
                0.031,
                wingmat[[1, 3, 2, 0, 1][(i + j) % 5]],
                0.03,
            )
if clay:
    # Rounded, hand-pressed overlapping shapes
    def pressed(a, b, r, deep, m):
        u, v, z = a
        du, dv, dz = np.array(b) - a
        width = math.hypot(du, dv)
        points = []
        for f in np.linspace(0, pi, 23):
            t = 0.5 - 0.5 * cos(f)
            r0 = sin(f) ** 0.805
            for th in np.linspace(0, 2 * pi, 20, endpoint=False):
                y = r * r0 * cos(th)
                points.append(
                    (
                        u + t * du + y * dv / width - 0.034 * sin(pi * t),
                        v + t * dv - y * du / width,
                        z
                        + t * dz
                        + deep * r0 * sin(th)
                        + 0.008 * sin(th * 3 + f * 8) * r0,
                    )
                )
        wingpart(both, m, points, grid(23, 20))

    # One pressed teardrop and four rolled tips.
    for j, (x, y) in enumerate(
        [(0.11, 2.47), (0.53, 2.34), (0.883, 2.02), (1.022, 1.51), (0.96, 0.996)]
    ):
        pressed(
            (-0.266, 0.652, 0.027 - j * 0.024),
            (x, y, -0.03 - j * 0.019),
            0.31,
            0.129,
            wingmat[[1, 4, 0, 3, 0][j]],
        )
    pressed((-0.29, 0.114, 0.05), (0.206, 1.98, 0.049), 0.47, 0.181, wingmat[0])
    for side in (-1, 1):
        for j, (x, y) in enumerate([(0.036, 1.471), (0.225, 1.269), (0.399, 1.033)]):
            pressed(
                (-0.262, 0.75 - 0.101 * j, 0.192 * side + 0.043),
                (x, y, 0.214 * side + 0.04),
                0.108,
                0.073,
                wingmat[2],
            )
# small holes and floral ornaments facing both surfaces
if puppet:
    for j in range(11):
        sphere(
            tail,
            (0.66 + 0.094 * j, -0.23, -0.053 - 0.003 * j),
            (0.033, 0.019, 0.013),
            amber,
            k=12,
        )

    def dot(x, y, z, w, h, m):
        pts = [
            (x + w * cos(i * pi / 12), y + h * sin(i * pi / 12), z) for i in range(24)
        ]
        wingpart(both, m, pts, [tuple(range(24))])

    for sign in [-1, 1]:
        for j in range(3):
            x = 0.083 - 0.055 * j
            y = 0.60 + j * 0.428
            z = 0.05 + 0.314 * sign
            for i in range(8):
                a = pi * i / 4
                dot(x + 0.134 * cos(a), y + 0.134 * sin(a), z, 0.04, 0.046, amber)
            dot(x, y, z, 0.057, 0.057, amber)
        for j in range(16):
            dot(
                0.51 + 0.145 * sin(j * 0.198),
                0.42 + j * 0.089,
                0.055 + sign * 0.205,
                0.019,
                0.018,
                amber,
            )
    for j in range(2):
        (
            tube(
                rig,
                [(x, -0.02, -0.14), (x + (-0.12 if j == 0 else 0.39), -0.02, -8.5)],
                0.016,
                bodymat,
            )
            if (x := [-0.47, 0.67][j])
            else None
        )
    for j in range(12):
        sphere(
            rig,
            (
                -0.87 + 0.059 * j,
                -0.416 - 0.115 * sin(j * 0.15),
                -0.049 - 0.176 * sin(j * 0.153),
            ),
            (0.021, 0.022, 0.018),
            amber,
            k=12,
        )
from mathutils import Euler

sys.path.insert(0, os.getcwd())
from timeline import *

# A flowering bough and two sets of independently planted toes
perchroot = group()
twig = mat("63403a" if not real else "503525", 0.67, 0.2, 27)
bark = mat("846144" if not real else "735434", 0.6, 0.2, 32)
leafcols = [mat(h, 0.5, 0.23, 31) for h in ["709931", "42824b", "8eb847", "a3bd49"]]
petals = [mat(h, 0.49, 0.24, 32) for h in ["ff8392", "ffc3bb", "ffaf86"]]
branchpts = [
    (-6, 0, -1.98, 1.99),
    (-3.66, -0.08, -1.24, 1.68),
    (-2.94, -0.16, -1.10, 1.5),
    (-2.36, -0.185, -1.081, 1.43),
    (-1.89, -0.154, -0.97, 1.32),
    (-1.14, -0.024, -0.84, 1.26),
    (-0.45, 0, -0.742, 1.12),
    (0.18, 0, -0.739, 1),
    (0.52, -0.26, -0.734, 0.92),
    (0.87, -0.61, -0.692, 0.89),
    (1.32, -0.78, -0.67, 0.75),
    (1.88, -0.87, -0.53, 0.65),
    (2.34, -0.96, -0.552, 0.55),
    (2.81, -1.13, -0.466, 0.43),
    (3.18, -1.2, -0.25, 0.21),
    (3.62, -1.21, -0.152, 0.01),
]
if not clay:
    branchpts = [
        (x, y if x < 0.19 else 0.33 * (x - 0.18), z, w) for x, y, z, w in branchpts
    ]


def limb(points, rad, material):
    v = []
    for j in range(len(points) - 1):
        a, z, c, d = map(
            np.array,
            [
                points[max(j - 1, 0)],
                points[j],
                points[j + 1],
                points[min(j + 2, len(points) - 1)],
            ],
        )
        for f in np.arange(0, 1, 0.1):
            v.append(
                tuple(
                    0.5
                    * (
                        2 * z
                        + (c - a) * f
                        + (2 * a - 5 * z + 4 * c - d) * f * f
                        + (-a + 3 * z - 3 * c + d) * f * f * f
                    )
                )
            )
    tube(perchroot, v, rad, material)


limb(branchpts, 0.09, twig)
for n in range(0 if real or clay else 7):
    phi = n * 0.79
    limb(
        [
            (
                x,
                y + cos(phi) * 0.087 * w,
                z + sin(phi) * 0.087 * w + 0.008 * sin(n * x),
                w,
            )
            for x, y, z, w in branchpts
        ],
        0.006,
        bark,
    )


def leaf(p, loc, sc, a, ma):
    if not real:
        return sphere(p, loc, (0.247 * sc, 0.064 * sc, 0.092 * sc), ma, a, k=18)
    vs = []
    fs = []
    for j in range(19):
        f = j / 18
        for k in range(-4, 5):
            u = k * 0.25
            vs.append(
                (
                    sc * (f - 0.5) * 0.61,
                    sc * (0.027 * abs(u) - 0.055 * sin(pi * f) + 0.06 * (f - 0.5)),
                    sc * (0.099 * (sin(pi * f) ** 0.85) * u + 0.04 * f * f),
                )
            )
        if j:
            n = j * 9
            for k in range(8):
                fs.append((n - 9 + k, n - 8 + k, n + 1 + k, n + k))
    a0 = mesh("leaves", p, ma, vs, fs)
    a0.location = loc
    a0.rotation_euler[1] = a
    a0.rotation_euler[0] = 0.44 * sin(loc[0] * 12)
    tube(a0, [(x, y - 0.006, z) for x, y, z in vs[4::9]], 0.003, leafcols[-1])
    for j in range(3, 15, 2):
        for sg in [-1, 1]:
            tube(
                a0,
                [
                    (x, y - 0.002, z, 1 - u * 0.24)
                    for u, (x, y, z) in enumerate(
                        [vs[(j + int(0.64 * q)) * 9 + 4 + sg * q] for q in range(5)]
                    )
                ],
                0.0017,
                leafcols[-1],
            )


def sprig(x, y, z, sc, dir):
    for side in [-1, 1]:
        dx = dir * 0.56 * sc
        dz = side * 0.56 * sc
        limb(
            [
                (x, y, z, 1),
                (x + dx * 0.4, y, z + dz * 0.46, 0.69),
                (x + dx * 0.96, y - 0.04, z + dz * 0.7, 0.36),
                (x + dx * 1.29, y, z + dz, 0.01),
            ],
            0.036,
            twig,
        )
        for j in range(5):
            a = side * (0.2 + (-1) ** j * 0.61) * dir
            f = 0.27 + 0.165 * j
            X = x + dx * 1.27 * f
            Z = z + dz * (f + 0.061 * sin(2 * pi * f))
            Y = y - 0.025
            a = -dir * side * (0.44 + 0.88 * (-1) ** j + 0.12 * sin(j)) + (
                pi if dir < 0 else 0
            )
            if real:
                a += 0.32 * sin(x * j + z)
            leafsize = sc * (0.67 + 0.35 * random.random())
            xx = X + 0.224 * leafsize * cos(a)
            zz = Z - 0.224 * leafsize * sin(a)
            tube(
                perchroot,
                [(X, Y, Z, 1), (xx, Y - 0.025, zz, 0.26)],
                0.014 * sc,
                leafcols[0],
            )
            leaf(perchroot, (xx, Y - 0.022, zz), leafsize, a, random.choice(leafcols))
        if side == 1 and not real:
            for i in range(6):
                a = i * pi / 3
                sphere(
                    perchroot,
                    (
                        x + 1.28 * dx + 0.096 * sc * cos(a),
                        y - 0.13,
                        z + dz + 0.096 * sc * sin(a),
                    ),
                    (0.118 * sc, 0.057 * sc, 0.072 * sc),
                    petals[i % 3],
                    -a,
                    k=16,
                )
            sphere(
                perchroot,
                (x + 1.28 * dx, y - 0.19, z + dz),
                (0.058 * sc,) * 3,
                ivory,
                k=16,
            )


if not toon:
    for x, y, z, u, d in [
        (-1.89, -0.16, -0.97, 1.12, -1),
        (-2.94, -0.16, -1.1, 0.95, -1),
        (1.88, -0.87 if clay else 0.55, -0.53, 0.82, 1),
        (2.8, -1.1 if clay else 0.86, -0.47, 0.89, 1),
    ]:
        sprig(x, y, z, u, d)
legs = group()
feet = mat("a35526" if clay else "473948" if not real else "424051", 0.54, 0.25, 32)
for s in [-1, 1]:
    x = -0.093 + 0.15 * s
    if real:
        for u in np.linspace(0.13, 0.95, 12):
            sphere(
                legs,
                (0.07 * (1 - u) + x * u, (0.15 - 0.098 * u) * s, -0.414 - 0.228 * u),
                (0.047 - 0.01 * u, 0.049 - 0.008 * u, 0.023),
                feet,
                -0.56,
                k=14,
            )
    tube(
        legs,
        [
            (0.146, 0.164 * s, -0.17, 1.5),
            (0.07, 0.15 * s, -0.414, 1.04),
            (x, 0.052 * s, -0.642, 0.74),
        ],
        0.046,
        feet,
    )
    for j in range(4):
        q = (j - 1.5) * 0.045
        d = 1 if j % 2 else -1
        tube(
            legs,
            [
                (x, 0.052 * s, -0.619, 1.4),
                (x + q, d * 0.08, -0.653, 0.88),
                (x + q * 1.3, d * 0.114, -0.719, 0.69),
                (x + q * 1.5, d * 0.097, -0.794, 0.34),
                (x + q * 1.6, d * 0.062, -0.832, 0.025),
            ],
            0.022,
            feet,
        )
# A saffron butterfly with paired wings, spots and antennae
bug = group()
obs = mat("331935", 0.39, 0.3)
gold = mat("ffb611", 0.4, 0.21, 17, lit=True)
lightgold = mat("fff487", 0.46, 0.23, 19, lit=True)
saffron = mat("f77710", 0.4, 0.22, 20, lit=True)
sphere(bug, (0, 0, 0), (0.121, 0.026, 0.027), obs, k=16)
sphere(bug, (-0.09, 0, 0.009), (0.042, 0.037, 0.036), obs, k=16)
flutters = []
for side in [-1, 1]:
    tube(
        bug,
        [
            (-0.092, side * 0.009, 0.012),
            (-0.159, side * 0.033, 0.064),
            (-0.17, side * 0.068, 0.082),
        ],
        0.005,
        obs,
    )
    sphere(bug, (-0.17, side * 0.068, 0.082), (0.012,) * 3, obs, k=10)
    hinge = group(bug)
    flutters.append(hinge)
    for j, (x, y, w, h) in enumerate(
        [(-0.063, 0.185, 0.137, 0.222), (0.103, 0.136, 0.11, 0.144)]
    ):
        base = group(hinge, (x, y * side, 0.013 * j))
        base.rotation_euler[2] = side * (0.42 if j == 0 else -0.58)
        for a, sh, sz, ma in [
            (0, 0.014, 1, obs),
            (-0.009, 0.018, 0.862, saffron),
            (-0.014, 0.02, 0.706, gold),
        ]:
            sphere(base, (0, a * side, 0), (w * sz, h * sz, sh), ma, k=24)
        for q in [-1, 1]:
            for k in range(6):
                a = pi * k / 6 + 0.22
                sphere(
                    base,
                    (w * 0.905 * cos(a), h * 0.902 * side * sin(a), q * 0.008),
                    (0.011, 0.012, 0.005),
                    lightgold,
                    k=10,
                )
            for k in range(3):
                a = pi * k / 3 + 0.51
                sphere(
                    base,
                    (w * 0.39 * cos(a), side * h * (0.39 * sin(a) - 0.014), q * 0.019),
                    (0.017, 0.022, 0.003),
                    lightgold,
                    k=10,
                )
            tube(
                base,
                [
                    (0, -h * 0.83 * side, q * 0.014),
                    (0, 0, q * 0.021),
                    (0, h * 0.76 * side, q * 0.012),
                ],
                0.004,
                saffron,
            )
for side in [-1, 1]:
    for i in [-1, 1]:
        tube(
            bug,
            [
                (0.042 * i, side * 0.009, 0),
                (0.056 * i, side * 0.031, -0.027),
                (0.053 * i, side * 0.056, -0.057),
            ],
            0.0045,
            obs,
        )
if clay:
    mirror = group(head)
    face2 = group(mirror, tuple(face.location))
    face2.rotation_euler = face.rotation_euler.copy()
    blink2 = group(face2)
    for item in list(blink.children):
        other = item.copy()
        scene.collection.objects.link(other)
        other.parent = blink2


def animate(frame):
    global contact
    t = frame / 24
    phase, glide = flight(t)
    rest = perch(t)

    def K(*keys):
        return curve(t, *keys)

    def P(x, y):
        return peak(t, x, y)

    def S(a, b):
        return smooth(a, b, t)

    # Arrive and depart in the same tracking coordinate system
    shift = K(
        (0, 0),
        (3.18, 0),
        (4.46, 12),
        (18.08, 12),
        (18.081, -11),
        (19.72, 0),
        (24.62, 0),
        (25.94, 12),
        (29.6, 12),
        (29.601, -10),
        (31.18, 0),
    )
    down = K(
        (0, 0),
        (3, 0),
        (4.36, -3.1),
        (18.13, -3.1),
        (19.68, 0),
        (24.4, 0),
        (25.7, -3.3),
        (29.8, -3.3),
        (31.14, 0),
    )
    perchroot.location = (shift, 0, down)
    if toon:
        perchroot.location = (0, 0, -10)
    w = K(
        (0, 7.86),
        (2.28, 6.57),
        (3.5, 9.82),
        (4.11, 9.03),
        (6, 10.65),
        (7.78, 8.52),
        (9.2, 8.1),
        (11.19, 13.71),
        (12.4, 12.65),
        (14.17, 8.18),
        (16.3, 9.29),
        (18.01, 10.73),
        (19.54, 8.19),
        (21.23, 6.56),
        (23, 6.29),
        (24.2, 7.06),
        (26, 9.12),
        (27.65, 11.12),
        (29.59, 8.12),
        (31.4, 7.18),
        (33.37, 5.79),
        (35.94, 4.22),
    )
    camx = K(
        (0, -0.5),
        (3, -0.9),
        (5, -0.15),
        (7, -0.74),
        (8, -0.41),
        (10, -0.73),
        (12, 0.1),
        (14, -0.64),
        (17, -0.24),
        (19.28, -0.25),
        (21, 0.1),
        (23, 0.23),
        (24.75, -0.5),
        (26, -0.27),
        (28, -0.96),
        (30, -0.21),
        (31.71, -0.38),
        (35.9, -0.64),
    )
    camz = K(
        (0, 0.02),
        (2.64, 0.355),
        (3.47, 0.52),
        (3.9, 0.06),
        (5.91, 0.47),
        (8, 0.12),
        (9.6, -0.125),
        (11, 0.32),
        (12.4, -0.39),
        (14.04, 0.09),
        (15.34, 0.32),
        (17.6, 0.38),
        (18.8, 0.23),
        (20, 0.262),
        (22, 0.325),
        (24.8, 0.055),
        (25.15, 0.41),
        (26, 0.13),
        (27.5, -0.22),
        (29, 0.17),
        (31.28, -0.012),
        (33, 0.29),
        (36, 0.70),
    )
    camera.location = (
        -2.65 - 1.54 * sin(t * 1.22) - 3.32 * P(11.69, 1.13) + 1.93 * P(21.9, 2.25),
        -15,
        1.23 + 1.86 * sin(t * 0.91 - 0.25) - 1.7 * P(11, 1.6),
    )
    camblend = S(29.7, 31.31)
    camera.location = camera.location.lerp(
        Vector((-6.96 + 3.54 * S(30, 34.6), -15, 2.66 - 2.69 * S(30, 33.3))), camblend
    )
    if toon:
        w *= 1 - 0.083 * P(9.12, 0.51) - 0.281 * P(11.32, 0.85) - 0.076 * P(14.64, 0.68)
        camx -= 0.402 * P(11.32, 1.19)
    if clay:
        w *= 1 - 0.092 * P(21.85, 1.62)
        # A short manually registered settle on the miniature.
        camx += 0.005 * sin(frame * 8.23)
        camz += 0.004 * sin(frame * 2.36)
        camz += 0.101 * P(21.43, 1.78)
    camera.data.ortho_scale = w
    if real:
        camera.data.dof.use_dof = True
        camera.data.dof.focus_object = face
        camera.data.dof.aperture_fstop = 2.55
    amp = 1 - 0.845 * glide
    signalf = sin(phase)
    climb = (
        0.21 * P(3.52, 0.49)
        + 0.18 * P(6.7, 0.72)
        + 0.24 * P(9.75, 0.71)
        - 0.26 * P(12.53, 0.85)
        + 0.183 * P(14.28, 0.6)
        - 0.21 * P(17.33, 0.93)
        + 0.24 * P(19.08, 0.6)
        + 0.22 * P(25.16, 0.63)
        + 0.18 * P(26.96, 0.81)
        - 0.17 * P(28.49, 0.88)
        + 0.24 * P(30.35, 0.54)
    )
    pitch = (0.028 + 0.037 * sin(phase - 0.5) + climb) * (1 - rest) + rest * (
        0.718
        + 0.027 * sin(t * 3.12)
        - 0.23 * P(2.91, 0.19)
        - 0.18 * P(24.38, 0.19)
        - 0.1 * P(19.83, 0.17)
        - 0.15 * P(31.29, 0.19)
        - 0.068 * P(22, 0.89)
    )
    pitch += 0.041 * sing(t)
    if real:
        pitch += 0.036 * rest
    if clay:
        # Ease into held poses with small imperfections in hand set angles.
        pitch += 0.048 * rest + 0.008 * sin(frame * 43.6)
    rig.rotation_euler[1] = pitch
    rig.rotation_euler[0] = (1 - rest) * (
        0.142 * sin(1.77 * t + 0.5)
        - 0.113
        + 0.35 * P(11.63, 0.76)
        - 0.255 * P(6.13, 0.75)
        + 0.244 * P(27.3, 0.94)
    )
    tilt = (
        0.087 * sin(t * 3.6)
        + 0.058
        - 0.14 * P(1.17, 0.34)
        + 0.12 * P(2.35, 0.39)
        - 0.26 * P(18.6, 0.39)
        - 0.08 * P(20.64, 0.67)
        + 0.17 * P(23.63, 0.45)
        + 0.129 * P(32.2, 0.49)
        + 0.11 * P(34.53, 0.49)
    )
    head.rotation_euler[1] = (
        -0.91 * pitch
        + tilt
        + (0.213 if real else 0.097) * sing(t)
        - 0.064 * P(33.94, 0.12)
        + 0.079 * P(34.4, 0.27)
    )
    head.rotation_euler[2] = (
        0.204 * P(1.16, 0.48)
        + 0.185 * P(10.41, 0.41)
        + 0.51 * P(21.13, 0.77)
        + 0.406 * P(22.35, 0.58)
        + 0.143 * P(33.06, 0.52)
    )
    for j, cr in enumerate(crests):
        cr.rotation_euler[1] = (
            (0.05 * sin(phase - 0.6 * j) * amp - 0.045) * (0.29 + 0.71 * (1 - rest))
            - 0.055 * rest
            + 0.032 * sin(t * 4.1 - 0.5 * j) * rest
            + 0.08 * sing(t)
            - 0.153 * P(33.97, 0.146)
            - 0.14 * P(24.32, 0.24)
        )
    turn = S(19.52, 20.32) * (1 - S(23.67, 24.21))
    if clay:
        head.rotation_euler[2] = head.rotation_euler[2] * (1 - turn) + 2.821 * turn
        head.rotation_euler = (
            Euler((0, -pitch, 0)).to_matrix()
            @ Euler((0, 0, head.rotation_euler[2])).to_matrix()
            @ Euler(
                (
                    0,
                    tilt
                    + 0.09 * pitch
                    + 0.097 * sing(t)
                    - 0.244 * turn
                    - 0.082 * turn * P(22.6, 0.41)
                    + 0.168 * P(23.77, 0.193),
                    0,
                )
            ).to_matrix()
        ).to_euler()
        head.location = (hx - 0.052 * turn, 0, hz + 0.148 * turn)
        mirror.scale = (1, -1, 1)
    if not clay and not os.environ.get("TRACK"):
        neck()
    jaw.rotation_euler[1] = -(0.493 if real else 0.33) * sing(t)
    tail.rotation_euler[1] = (
        0.075 * cos(phase - 0.59) * amp + 0.049 + 0.072 * sin(t * 3)
    ) * (1 - rest) + (0.129 + 0.048 * sin(t * 3.1)) * rest
    tail.scale.y = (
        (1.03 + rest * 0.493 if real else 1.03)
        + 0.27 * (1 - rest)
        + 0.52 * glide
        + 0.67 * P(19.2, 0.31)
        + 0.65 * P(30.8, 0.33)
    )
    tail.rotation_euler[0] = 0.21 * (1 - rest) * sin(t * 1.57) + 0.11 * glide
    blink.scale.z = 1 - 0.965 * max(
        P(z, 0.066 if not clay else 0.081)
        for z in [
            0.76,
            2.92,
            5.51,
            10.24,
            13.78,
            16.4,
            19.76,
            21.15,
            22.85,
            24.37,
            28.11,
            31.32,
            32.93,
        ]
    )
    blink.scale.z *= 1 - 0.976 * P(34.43, 0.131)
    pupil.location.x = -es * (0.075 + 0.092 * S(33.06, 33.62) + 0.081 * P(1.79, 0.65))
    if clay:
        blink2.scale.z = blink.scale.z
        for kid in blink2.children:
            if kid.data == pupil.data:
                kid.location.x = -es * (0.07 + 0.054 * turn)
                kid.location.z = es * (0.05 - 0.235 * turn + 0.32 * P(23.96, 0.43))
    hoppy = (
        0.31 * P(3.47, 0.244)
        + 0.26 * P(24.97, 0.25)
        + 0.25 * P(19.27, 0.33)
        + 0.3 * P(30.82, 0.32)
    )
    rig.location.z = (
        (-0.05 * cos(phase - 0.12) * amp + 0.109 * sin(t * 2.52)) * (1 - rest)
        + rest
        * (
            0.028
            + 0.012 * sin(4.1 * t)
            - 0.108 * P(2.91, 0.154)
            - 0.097 * P(24.36, 0.16)
            - 0.1 * P(19.83, 0.153)
            - 0.089 * P(31.28, 0.18)
        )
        + hoppy
    )
    aim(camera, (camx, 0, camz + 0.08 * cos(phase) * amp * (1 - rest)))
    feetout = 1 - S(3.18, 3.64) + S(19.19, 19.71) - S(24.66, 25.03) + S(30.74, 31.17)
    legs.rotation_euler[1] = -1.39 * (1 - feetout)
    legs.location.z = rig.location.z * (1 - rest) + 0.096 * (1 - feetout)
    legs.location.x = -0.099 * (1 - feetout)
    up = max(0, -sin(phase)) ** 1.5
    th = (
        np.array(
            [
                1.04 * cos(phase + 0.22) + 0.18,
                1.07 * cos(phase - 0.085) + 0.146,
                1.12 * cos(phase - 0.34) + 0.065 - 0.43 * up,
                1.14 * cos(phase - 0.50) - 0.012 - 0.52 * up,
            ]
        )
        * amp
        + 0.09
    )
    th = np.maximum(th, -0.67)
    th += 0.39 * glide + 0.16 * P(19.23, 0.34) + 0.17 * P(30.87, 0.3)
    shelter = S(19.63, 20.57) * (1 - S(23.47, 24.17))
    fold = 1 - S(2.9, 3.35) + S(19.23, 19.89) - S(24.25, 24.83) + S(30.74, 31.43)
    for side, meshdata, v in ([] if os.environ.get("TRACK") else parts):
        x, s, h = v.T
        g = np.array(
            [
                np.clip(s - 0.234, 0, 0.607),
                np.clip(s - 0.841, 0, 0.621),
                np.clip(s - 1.462, 0, 0.554),
                np.maximum(s - 2.016, 0),
            ]
        )
        angle = np.interp(s, [0.5, 1.23, 1.68, 2.52], th) - 0.182 * x * sin(phase) * amp
        Y = 0.234 + 0.87 * np.sum(g * np.cos(th[:, None]), axis=0) - h * np.sin(angle)
        Z = (
            0.115
            + 0.786 * np.sum(g * np.sin(th[:, None]), axis=0)
            + h * np.cos(angle)
            - 0.106 * x * np.sin(phase) * amp
        )
        X = (
            x
            + (0.43 * up + 0.10 * cos(phase)) * np.maximum(s - 1.27, 0) * amp
            - 0.09 * sin(phase) * s
        )
        if fold:
            cf = 0.91 if real else 1.059 if clay else 0.939
            xf = (
                (-0.622 if real else -0.52)
                + (0.592 if clay else 0.728) * s
                + (0.26 if clay else 0.33) * x
            )
            yf = cf * (
                0.46 - 0.103 * (s - 0.87) ** 2 - 0.113 * (x - 0.24) ** 2 + 0.66 * h
            )
            zf = 0.139 - 0.442 * (x - 0.03) - 0.085 * (s - 0.41)
            if side < 0 and shelter:

                def blend(a, b):
                    return (1 - shelter) * a + shelter * b

                xf = blend(xf, -0.387 + 0.767 * s + 0.357 * x)
                zf = blend(zf, 0.169 + 0.803 * s - 0.082 * s * s - 0.45 * x)
                yf = blend(yf, 0.375 + 0.221 * s + 0.70 * h)
            X = (1 - fold) * X + fold * xf
            Y = (1 - fold) * Y + fold * yf
            Z = (1 - fold) * Z + fold * zf
        meshdata.vertices.foreach_set(
            "co", np.stack([X, side * Y, Z], axis=1).astype(np.float32).ravel()
        )
        meshdata.update()
    # Let the insect falter, settle under the near wing and return to the ivory bill.
    bx = K(
        (0, -5.49),
        (0.72, -2.39),
        (1.53, -1.97),
        (2.31, -1.81),
        (3.46, -3.42),
        (4.81, -2.28),
        (6.07, -3.63),
        (8, -2.56),
        (9.24, -2.22),
        (10.78, -3.49),
        (12.27, -4.26),
        (14.21, -2.51),
        (16.14, -2.84),
        (17.6, -2.48),
        (18.25, -2.15),
        (19.71, 1.261),
        (23.68, 1.261),
        (24.33, 0.77),
        (24.91, -1.72),
        (25.48, -2.57),
        (27, -2.39),
        (28.27, -3.62),
        (29.9, -2.81),
        (31.16, -2.39),
        (32.9, -1.92),
        (34, -1.17),
    )
    bz = K(
        (0, 0.28),
        (0.64, 0.79),
        (1.17, 1.41),
        (2.21, 1.09),
        (3.12, 1.53),
        (4.22, 0.62),
        (5.57, -0.62),
        (6.69, 0.87),
        (8, 0.57),
        (9.48, 1.1),
        (10.94, 1.95),
        (12.73, -1.55),
        (14.17, 0.69),
        (15.32, 1.02),
        (16.3, 0.42),
        (17.32, -0.24),
        (17.82, 0.58),
        (18.79, -1.26),
        (19.6, -0.583),
        (23.74, -0.583),
        (24.72, 1.99),
        (25.26, 1.56),
        (26.38, 0.83),
        (27.92, 1.66),
        (29.43, -0.17),
        (30.6, 0.55),
        (31.69, 1.42),
        (32.46, 0.92),
        (33.67, 1.19),
    )
    if clay and 24.22 < t < 25.25:
        bz -= 0.411 * P(24.77, 0.182)
        bx -= 0.287 * P(24.89, 0.179)
    landed = S(19.24, 19.7) * (1 - S(23.67, 24.21))
    stop = S(32.8, 33.75)
    jolt = 1 - landed
    bz += jolt * (0.095 * sin(6.38 * t) + 0.046 * cos(11.1 * t))
    bx += jolt * 0.105 * sin(4.3 * t)
    bp = Vector((bx, -0.54 - 0.353 * S(18.4, 19.53) + 0.42 * S(24, 25), bz))

    def loc(obj, v):
        return obj.location + obj.rotation_euler.to_matrix() @ v

    contact = loc(rig, loc(head, loc(bill, Vector((-0.295, -0.008, 0.142)))))
    bug.location = bp.lerp(contact, stop)
    bug.rotation_euler[2] = (
        -0.58
        + 0.33 * sin(3.43 * t) * jolt
        + pi * S(18.5, 19.63)
        - pi * S(23.86, 25.12)
        + pi * S(31.31, 32.93)
    )
    bug.rotation_euler[1] = 0.22 * sin(4.63 * t) * (1 - stop) * jolt
    bug.rotation_euler[0] = 0.22 * sin(5.01 * t) * (1 - stop) * jolt
    wing = 0.78 + 0.66 * cos(2 * pi * 3.32 * t + 0.62 * sin(t * 2.2))
    wing = (1 - landed - stop) * wing + (landed + stop) * (1.11 + 0.28 * sin(t * 6.9))
    wing = wing * (1 - stop) + stop * (
        1.22 - 0.67 * P(34.11, 0.27) + 0.055 * sin(t * 6)
    )
    for i, hg in enumerate(flutters):
        hg.rotation_euler[0] = (-1 if i == 0 else 1) * wing
    bug.scale = (1.20 - 0.41 * stop - 0.1 * landed,) * 3


out = os.getenv("OUT", "frames")
for f in map(int, args[1:]):
    animate(f + float(os.getenv("DT", "0")))
    scene.render.filepath = os.path.abspath(out + "/%d_%03d.png" % (mode, f))
    if os.environ.get("TRACK"):

        def project(pt):
            local = camera.rotation_euler.to_matrix().transposed() @ (
                pt - camera.location
            )
            return (
                800 + local.x * 1600 / camera.data.ortho_scale,
                450 - local.y * 1600 / camera.data.ortho_scale,
            )

        print(
            "TRACK",
            f,
            *project(bug.location),
            *project(contact),
            camera.data.ortho_scale,
        )
    else:
        b.ops.render.render(write_still=True)
