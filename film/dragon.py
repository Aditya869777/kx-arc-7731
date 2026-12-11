"""
dragon.py - the fire dragon: a long Chinese-style serpent that bursts out of the crater, circles the volcano, sweeps
past the lens and climbs into the sun.

How it is built (every frame, as a pure function of the frame):
  flight    the head follows a keyed path (centripetal Catmull-Rom). The body is the head's own history: the spine is
            the path the head has already flown, resampled by arc length - so the body flows exactly through the air
            the head carved, and comes out of the crater the way the head went in.
  life      a travelling wave runs down the spine (up-down, like an eel), a smaller one sideways; the head pitches with
            it, turns to snarl at the camera as it passes, and the jaw opens on every roar.
  skin      body, head, jaw and legs are one cage mesh under a Subdivision Surface modifier: organic, never faceted.
            The head is lofted from cross-sections (skull, brow ridges, cheeks, a long muzzle with an upturned snout and
            nostril bulbs); the jaw is its own loft, hinged. Topology never changes, so only coordinates are written.
  details   antler horns with tines, rows of teeth, glowing slit-pupil eyes, four legs with four-toed claws that paddle
            the air, a mane and a dorsal crest of flame, whiskers and a beard that stream behind.
  material  crimson-black scales (domed, overlapping), a gold plated belly, and fire in the seams between the scales.
"""
import math
import numpy as np
import bpy

import kit
from kit import T, clamp, smoothstep, bell, hash01, log, norm, Track

# ============================================================================================ proportions
LENGTH = 66.0            # nose to tail tip, world units
RINGS = 168              # body cross-sections
SEG = 20                 # points around each cross-section
SPACING = LENGTH / (RINGS - 1)
FRONT_LEG = 22           # ring index of the shoulders
REAR_LEG = 82            # ring index of the hips


def radius(u):
    """Body radius along the length (u: 0 at the neck, 1 at the tail tip)."""
    u = np.asarray(u, dtype=np.float64)
    neck = 1.35 + 2.2 * u
    chest = 1.55 + 0.75 * np.sin(np.clip((u - 0.04) / 0.2, 0, 1) * np.pi / 2)
    tail = np.maximum(0.1, 2.3 * (1 - (u - 0.26) / 0.74) ** 1.25)
    r = np.where(u < 0.04, neck, np.where(u < 0.26, chest, tail))
    # muscles swell at the shoulders and hips
    r = r * (1 + 0.08 * np.exp(-((u - FRONT_LEG / RINGS) / 0.03) ** 2) + 0.07 * np.exp(-((u - REAR_LEG / RINGS) / 0.03) ** 2))
    return r


# ============================================================================================ the flight
KEYS = [
    (150, (0.0, 0.0, -160.0)), (250, (0.0, 0.0, -92.0)), (330, (0.0, 0.0, -30.0)),
    (T['erupt'], (0.0, 0.0, 31.0)),            # 372: through the magma
    (386, (0.6, 1.0, 52.0)),
    (T['climb'], (1.6, 2.6, 72.0)),            # 402
    (420, (10.0, 10.0, 84.0)),
    (T['circle'], (34.0, 34.0, 80.0)),         # 440: round the mountain
    (466, (48.0, 0.0, 76.0)),
    (492, (34.0, -34.0, 70.0)),
    (T['toward'], (0.0, -48.0, 66.0)),         # 520: it turns on the camera
    (545, (-22.0, -58.0, 62.0)),
    (T['pass_'], (-50.0, -62.0, 64.0)),        # 566: past the lens
    (T['sky'], (-86.0, -24.0, 72.0)),          # 600: away, up toward the sun
    (630, (-140.0, 40.0, 80.0)),
    (T['sky_end'], (-215.0, 150.0, 105.0)),
    (720, (-340.0, 330.0, 150.0)),
    (820, (-520.0, 600.0, 210.0)),
]
FLIGHT = Track(KEYS)


def head_pos(f):
    p = FLIGHT(f)
    # a slow living drift on top of the path
    return p + np.array([math.sin(f * 0.07) * 0.9, math.cos(f * 0.055) * 0.9, math.sin(f * 0.09) * 0.5])


def visible(f):
    return T['erupt'] - 4 <= f <= T['sky_end'] + 50


def roar(f):
    """How wide the jaw is open: the roar out of the crater, the snarl as it passes, a call as it leaves."""
    return float(max(bell(f, T['erupt'] + 16, 10), 0.95 * bell(f, T['pass_'] - 8, 9), 0.7 * bell(f, 618, 10)))


def fire_level(f):
    """How hard the dragon burns: blazing as it comes out of the magma, then a steady inner fire."""
    return float(0.75 + 0.9 * bell(f, T['erupt'] + 8, 22) + 0.15 * math.sin(f * 0.3))


def look_at_camera(f):
    return float(0.55 * bell(f, T['pass_'] - 6, 13))


# ============================================================================================ the spine
_SPINES = {}


def spine(f):
    """(RINGS, 3) spine points from the head backward, plus frames (T, N, B), for frame f (cached)."""
    key = round(f * 4) / 4
    if key in _SPINES:
        return _SPINES[key]
    ts = np.arange(key, key - 160.0, -0.25)
    P = np.array([head_pos(t) for t in ts])
    S = kit.resample(P, SPACING, RINGS)
    Tn, Nn, Bn = kit.transport_frames(S)
    u = np.arange(RINGS) / (RINGS - 1)
    # the swimming wave: up-down down the body, travelling backward; a smaller sideways wave
    amp_v = 1.7 * smoothstep(0.0, 0.18, u) * (1 - 0.4 * u)
    amp_h = 0.9 * smoothstep(0.05, 0.3, u)
    phase = 2 * np.pi * u * 2.1 - key * 0.21
    S = S + Bn * (amp_v * np.sin(phase))[:, None] + Nn * (amp_h * np.sin(phase * 0.5 + 1.3))[:, None]
    Tn, Nn, Bn = kit.transport_frames(S)
    out = (S, Tn, Nn, Bn)
    if len(_SPINES) > 600:
        _SPINES.clear()
    _SPINES[key] = out
    return out


def surface_points(f, u, ang, lift=1.0):
    """Points on the skin at fractions u (0..1) and angles ang, pushed out by lift x radius. For fire and sparks."""
    S, Tn, Nn, Bn = spine(f)
    i = np.clip((np.asarray(u) * (RINGS - 1)).astype(int), 0, RINGS - 1)
    r = radius(i / (RINGS - 1)) * lift
    out = S[i] + Nn[i] * (np.cos(ang) * r)[:, None] + Bn[i] * (np.sin(ang) * r)[:, None]
    return out, Tn[i], Nn[i] * np.cos(ang)[:, None] + Bn[i] * np.sin(ang)[:, None]


def head_frame(f, cam_pos=None):
    """Origin and axes of the head: x forward, y left, z up - turned toward the camera when it snarls."""
    S, Tn, Nn, Bn = spine(f)
    o = S[0]
    x, y, z = Tn[0].copy(), Nn[0].copy(), Bn[0].copy()
    # the head pitches against the body wave, so it stays level and purposeful
    pitch = -0.18 * math.sin(-f * 0.21)
    x, z = x * math.cos(pitch) + z * math.sin(pitch), z * math.cos(pitch) - x * math.sin(pitch)
    w = look_at_camera(f)
    if cam_pos is not None and w > 0.01:
        to_cam = norm(np.asarray(cam_pos) - o)
        x = norm(x * (1 - w) + to_cam * w)
        y = norm(np.cross(z, x))
        z = np.cross(x, y)
    return o, x, y, z


def mouth(f, cam_pos=None):
    """Where the fire comes out and which way it goes."""
    o, x, y, z = head_frame(f, cam_pos)
    return o + x * 9.4 - z * 0.1, norm(x - z * 0.12 * roar(f)), z


# ============================================================================================ the head, in head space
HEAD_ST = np.array([0.0, 1.0, 2.2, 3.4, 4.6, 5.8, 7.0, 8.0, 8.8, 9.4, 9.85])
HEAD_W = np.array([1.5, 1.78, 1.9, 1.72, 1.38, 1.16, 1.02, 0.96, 0.86, 0.6, 0.22])
HEAD_TOP = np.array([1.45, 1.8, 2.0, 1.72, 1.22, 0.98, 0.88, 0.98, 1.05, 0.82, 0.38])
HEAD_BOT = np.array([-1.2, -1.1, -0.92, -0.6, -0.45, -0.4, -0.36, -0.36, -0.3, -0.2, -0.05])
HS = 18                  # points around a head loop
HEAD_SCALE = 1.05


def _bump(x, phi, xc, xw, pc, pw):
    dp = np.angle(np.exp(1j * (phi - pc)))
    return np.exp(-((x - xc) / xw) ** 2) * np.exp(-(dp / pw) ** 2)


def head_loops():
    """(stations, HS, 3) head points in head space (x forward, y left, z up)."""
    phi = 2 * np.pi * np.arange(HS) / HS
    loops = []
    for x, w, zt, zb in zip(HEAD_ST, HEAD_W, HEAD_TOP, HEAD_BOT):
        c, s = np.cos(phi), np.sin(phi)
        n = 2.6
        y = w * np.sign(c) * np.abs(c) ** (2 / n)
        z = np.where(s >= 0, zt * np.abs(s) ** (2 / n), zb * np.abs(s) ** (2 / n))
        z = z + 0.25
        # brow ridges over the eyes, flaring cheeks, nostril bulbs on the upturned snout
        out = (0.5 * _bump(x, phi, 2.9, 0.85, math.radians(55), 0.45) + 0.5 * _bump(x, phi, 2.9, 0.85, math.radians(125), 0.45)
               + 0.38 * _bump(x, phi, 1.1, 0.9, math.radians(-12), 0.5) + 0.38 * _bump(x, phi, 1.1, 0.9, math.radians(192), 0.5)
               + 0.3 * _bump(x, phi, 8.75, 0.45, math.radians(62), 0.4) + 0.3 * _bump(x, phi, 8.75, 0.45, math.radians(118), 0.4))
        rad = np.stack([np.cos(phi), np.sin(phi)], 1)
        y = y + rad[:, 0] * out
        z = z + rad[:, 1] * out
        loops.append(np.stack([np.full(HS, x), y, z], 1) * HEAD_SCALE)
    return np.array(loops)


JAW_ST = np.array([0.8, 2.0, 3.4, 4.8, 6.2, 7.4, 8.4, 9.1])
JAW_W = np.array([1.25, 1.3, 1.15, 0.98, 0.84, 0.7, 0.5, 0.24])
JAW_D = np.array([1.05, 0.95, 0.78, 0.6, 0.5, 0.42, 0.32, 0.15])
JS = 12
HINGE = np.array([0.9, 0.0, -0.45])


def jaw_loops(open_angle):
    phi = 2 * np.pi * np.arange(JS) / JS
    loops = []
    for x, w, d in zip(JAW_ST, JAW_W, JAW_D):
        c, s = np.cos(phi), np.sin(phi)
        y = w * np.sign(c) * np.abs(c) ** 0.8
        z = np.where(s >= 0, 0.12 * s, -d * np.abs(s) ** 0.8) - 0.4
        loops.append(np.stack([np.full(JS, x), y, z], 1))
    J = np.array(loops) * HEAD_SCALE
    return _hinge(J, open_angle)


def _hinge(P, a):
    rel = P - HINGE
    c, s = math.cos(a), math.sin(a)
    x = rel[..., 0] * c + rel[..., 2] * s
    z = -rel[..., 0] * s + rel[..., 2] * c
    return np.stack([x, rel[..., 1], z], -1) + HINGE


def teeth(open_angle):
    """Cones on the upper jaw edge and the lower jaw, fangs at the front: (tips, bases, radii)."""
    out = []
    for side in (-1, 1):
        for k, x in enumerate(np.linspace(3.2, 8.6, 8)):
            w = np.interp(x, HEAD_ST, HEAD_W) * 0.86
            zb = np.interp(x, HEAD_ST, HEAD_BOT) + 0.25
            ln = 0.75 if k in (6,) else 0.36 + 0.06 * (k % 2)
            base = np.array([x, side * w, zb]) * HEAD_SCALE
            out.append((base, base + np.array([0.05, -side * 0.05, -ln]), 0.12 if k != 6 else 0.17))
        for k, x in enumerate(np.linspace(3.0, 8.0, 7)):
            w = np.interp(x, JAW_ST, JAW_W) * 0.85
            base = _hinge(np.array([[x, side * w, -0.32]]) * HEAD_SCALE, open_angle)[0]
            up = _hinge(np.array([[x + 0.05, side * w * 0.95, 0.1 + (0.45 if k == 6 else 0.22)]]) * HEAD_SCALE, open_angle)[0]
            out.append((base, up, 0.1 if k != 6 else 0.15))
    return out


def horns():
    """Antlers: a main beam sweeping back and up, with two tines. Returns lists of (points, radii)."""
    out = []
    for side in (-1, 1):
        s = np.linspace(0, 1, 11)
        beam = np.stack([1.0 - 5.6 * s, side * (0.75 + 1.5 * s), 1.75 + 2.7 * s - 1.1 * s * s], 1) * HEAD_SCALE
        out.append((beam, np.linspace(0.34, 0.06, 11)))
        for s0, d, ln in ((0.35, (0.3, side * 0.25, 1.0), 1.5), (0.68, (-0.2, side * 0.45, 0.9), 1.2)):
            b = beam[int(s0 * 10)]
            dv = np.array(d) / np.linalg.norm(d)
            tt = np.linspace(0, 1, 5)
            tine = b + dv[None] * (tt * ln)[:, None] * HEAD_SCALE + np.array([0, 0, 0.25])[None] * (tt * tt)[:, None]
            out.append((tine, np.linspace(0.18, 0.04, 5)))
    return out


def eye_spheres():
    """Two eyes as low spheres with UVs whose u = 0.5 looks straight forward (the slit pupil sits there)."""
    V, F, UV = [], [], []
    nu, nv = 14, 9
    for side in (-1, 1):
        c = np.array([3.0, side * 1.28, 1.08]) * HEAD_SCALE
        r = 0.44
        base = len(V)
        for j in range(nv):
            lat = -math.pi / 2 + math.pi * j / (nv - 1)
            for i in range(nu):
                th = 2 * math.pi * i / nu
                d = np.array([math.cos(lat) * math.cos(th), math.cos(lat) * math.sin(th), math.sin(lat)])
                V.append(c + d * r * np.array([1.0, 0.85, 0.75]))
                UV.append(((th / (2 * math.pi) + 0.5) % 1.0, j / (nv - 1)))
        for j in range(nv - 1):
            for i in range(nu):
                a = base + j * nu + i
                b = base + j * nu + (i + 1) % nu
                F.append((a, b, b + nu, a + nu))
    return np.array(V), F, np.array(UV)


# ============================================================================================ the legs
def leg(S, Tn, Nn, Bn, ring, side, f, phase0):
    """One leg: shoulder -> elbow -> wrist -> palm, then four toes with claws. Returns (tubes, claws)."""
    r = float(radius(ring / (RINGS - 1)))
    sc = r / 2.1
    t, n, b = Tn[ring], Nn[ring] * side, Bn[ring]
    ph = f * 0.16 + phase0
    shoulder = S[ring] + n * r * 0.72 - b * r * 0.32
    d1 = norm(n * 0.62 - b * 0.55 + t * (0.38 * math.sin(ph)))
    elbow = shoulder + d1 * 2.6 * sc
    d2 = norm(-b * 0.75 + t * (0.45 + 0.45 * math.cos(ph)) + n * 0.22)
    wrist = elbow + d2 * 2.3 * sc
    d3 = norm(t * 0.85 - b * 0.35 + n * 0.1)
    palm = wrist + d3 * 0.75 * sc
    tubes = [(np.array([shoulder, (shoulder + elbow) / 2 + b * 0.15 * sc, elbow, (elbow + wrist) / 2, wrist, palm]),
              np.array([0.62, 0.58, 0.42, 0.36, 0.3, 0.27]) * sc)]
    claws = []
    curl = 0.4 + 0.35 * (0.5 + 0.5 * math.sin(ph + 1.0))
    for k, spread in enumerate((-0.45, 0.0, 0.45, math.pi)):
        if spread == math.pi:
            d = norm(-t * 0.7 + n * 0.5 - b * 0.2)
        else:
            d = norm(t * math.cos(spread) + n * math.sin(spread) * 0.9 - b * 0.15)
        j1 = palm + d * 0.7 * sc
        d2c = norm(d - b * curl)
        j2 = j1 + d2c * 0.55 * sc
        tubes.append((np.array([palm, j1, j2]), np.array([0.15, 0.12, 0.1]) * sc))
        tip = j2 + norm(d2c - b * 0.6) * 0.5 * sc
        claws.append((j2, tip, 0.1 * sc))
    return tubes, claws


# ============================================================================================ geometry helpers
def cone(base, tip, rad, S=6):
    """A cone from base to tip: verts, tri faces."""
    d = norm(tip - base)
    a1 = norm(np.cross(d, [0.0, 0.0, 1.0]) if abs(d[2]) < 0.95 else np.cross(d, [1.0, 0.0, 0.0]))
    a2 = np.cross(d, a1)
    ang = 2 * np.pi * np.arange(S) / S
    ring = base + (np.cos(ang)[:, None] * a1 + np.sin(ang)[:, None] * a2) * rad
    V = np.vstack([ring, tip[None]])
    F = [(k, (k + 1) % S, S) for k in range(S)] + [tuple(range(S - 1, -1, -1))]
    return V, F


class Builder:
    """Accumulates verts/faces/uvs of many parts into one mesh."""

    def __init__(self):
        self.V, self.F, self.UV = [], [], []
        self.n = 0

    def add(self, V, F, UV=None):
        V = np.asarray(V, dtype=np.float64)
        self.V.append(V)
        self.F += [tuple(int(i) + self.n for i in f) for f in F]
        self.UV.append(np.zeros((len(V), 2)) if UV is None else np.asarray(UV, dtype=np.float64))
        self.n += len(V)

    def arrays(self):
        if not self.V:
            return np.zeros((0, 3)), [], np.zeros((0, 2))
        return np.vstack(self.V), self.F, np.vstack(self.UV)


def to_world(P, o, x, y, z):
    P = np.asarray(P, dtype=np.float64)
    return o + P[..., 0:1] * x + P[..., 1:2] * y + P[..., 2:3] * z


# ============================================================================================ materials
def skin_material():
    m, g = kit.material('DragonSkin')
    uv = g.out(g.node('ShaderNodeUVMap'), 'UV')
    t = g.uniform(lambda f: f / kit.FPS, 'time')
    fire = g.uniform(fire_level, 'fire')
    ux, uy, uz = g.sep(uv)
    # scale space: along the body x, around it y, sized so scales are ~0.8 units
    sp = g.comb(g.mul(ux, LENGTH / 0.45), g.mul(uy, 14.0 / 0.45), 0.0)
    f1 = g.voronoi(sp, scale=1.0, feature='F1', out='Distance', rand=0.65)
    edge = g.voronoi(sp, scale=1.0, feature='DISTANCE_TO_EDGE', out='Distance', rand=0.65)
    dome = g.maprange(f1, 0.0, 0.7, 1.0, 0.0)
    # the belly faces down: around v = 0.75
    belly = g.maprange(g.math('ABSOLUTE', g.sub(uy, 0.75)), 0.16, 0.07, 0.0, 1.0)
    plates = g.math('SINE', g.mul(ux, LENGTH * 2.4))
    plate_h = g.maprange(plates, -1.0, 1.0, 0.0, 1.0)
    scale_col = g.ramp(dome, [(0.0, (0.006, 0.001, 0.001)), (0.45, (0.1, 0.008, 0.005)), (1.0, (0.3, 0.03, 0.012))])
    grain = g.noise(sp, scale=0.35, detail=4)
    scale_col = g.mix(g.maprange(grain, 0.35, 0.7, 0.0, 0.35), scale_col, (0.05, 0.01, 0.008))
    col = g.mix(belly, scale_col, g.ramp(plate_h, [(0.0, (0.2, 0.1, 0.03)), (1.0, (0.62, 0.38, 0.11))]))
    height = g.mix(belly, g.mul(dome, dome), plate_h, kind='FLOAT')
    bump = g.node('ShaderNodeBump', Strength=0.7, Distance=0.12, Height=height)
    # fire in the seams between scales, flickering, brightest along the flanks
    seam = g.maprange(edge, 0.0, 0.045, 1.0, 0.0)
    flick = g.noise(sp, scale=0.18, detail=3, w=g.mul(t, 1.6))
    heat = g.mul(g.mul(seam, g.maprange(flick, 0.3, 0.7, 0.35, 1.0)), g.mul(fire, g.sub(1.0, belly)))
    em_col = g.ramp(heat, [(0.0, (0, 0, 0)), (0.25, (0.7, 0.05, 0.0)), (0.6, (1.0, 0.35, 0.03)), (1.0, (1.0, 0.8, 0.3))])
    bs = g.node('ShaderNodeBsdfPrincipled', **{'Base Color': col, 'Roughness': g.mix(belly, 0.32, 0.5, kind='FLOAT'),
                                               'Normal': g.out(bump, 'Normal'), 'Emission Color': em_col,
                                               'Emission Strength': 3.0, 'Coat Weight': 0.25, 'Coat Roughness': 0.2})
    # a hot rim all round the silhouette: the dragon is lit from inside
    lw = g.node('ShaderNodeLayerWeight', Blend=0.25)
    rim = g.mul(g.math('POWER', g.out(lw, 'Facing'), 2.5), g.mul(fire, 1.0))
    rim_em = g.emission((1.0, 0.3, 0.04), rim)
    ad = g.node('ShaderNodeAddShader')
    g.feed(ad.inputs[0], bs)
    g.feed(ad.inputs[1], rim_em)
    g.surface(ad.outputs[0])
    return m


def bone_material():
    m, g = kit.material('DragonBone')
    uv = g.out(g.node('ShaderNodeUVMap'), 'UV')
    ux, uy, uz = g.sep(uv)
    col = g.ramp(ux, [(0.0, (0.55, 0.45, 0.32)), (0.6, (0.32, 0.22, 0.14)), (1.0, (0.03, 0.02, 0.02))])
    rid = g.noise(g.comb(g.mul(ux, 40.0), g.mul(uy, 4.0), 0.0), scale=1.0, detail=3)
    bump = g.node('ShaderNodeBump', Strength=0.4, Distance=0.05, Height=rid)
    bs = g.node('ShaderNodeBsdfPrincipled', **{'Base Color': col, 'Roughness': 0.38, 'Normal': g.out(bump, 'Normal')})
    g.surface(bs)
    return m


def eye_material():
    m, g = kit.material('DragonEye')
    uv = g.out(g.node('ShaderNodeUVMap'), 'UV')
    ux, uy, uz = g.sep(uv)
    du = g.math('ABSOLUTE', g.sub(ux, 0.5))
    dv = g.math('ABSOLUTE', g.sub(uy, 0.55))
    slit = g.mul(g.maprange(du, 0.035, 0.015, 0.0, 1.0), g.maprange(dv, 0.32, 0.22, 0.0, 1.0))
    iris = g.ramp(g.maprange(g.vmath('LENGTH', g.comb(g.mul(du, 2.0), dv, 0.0)), 0.0, 0.5, 0.0, 1.0),
                  [(0.0, (1.0, 0.85, 0.3)), (0.6, (1.0, 0.4, 0.04)), (1.0, (0.4, 0.05, 0.0))])
    col = g.mix(slit, iris, (0.0, 0.0, 0.0))
    bs = g.node('ShaderNodeBsdfPrincipled', **{'Base Color': (0.02, 0.01, 0.0), 'Roughness': 0.05,
                                               'Emission Color': col, 'Emission Strength': g.mul(g.sub(1.0, slit), 22.0)})
    g.surface(bs)
    return m


def strand_material(name, strength=10.0, alpha=0.9):
    """Flame strands (mane, crest, whiskers, beard): white-hot at the root, red and fading at the tip, flickering."""
    m, g = kit.material(name, blended=True)
    uv = g.out(g.node('ShaderNodeUVMap'), 'UV')
    t = g.uniform(lambda f: f / kit.FPS, 'time')
    ux, uy, uz = g.sep(uv)
    n = g.noise(g.comb(g.sub(g.mul(ux, 3.0), g.mul(t, 2.5)), g.mul(uy, 2.0), 0.0), scale=2.0, detail=5, w=g.mul(t, 0.8))
    heat = g.sub(1.0, ux)
    heat = g.mul(heat, g.maprange(n, 0.25, 0.75, 0.55, 1.2))
    col = g.ramp(heat, [(0.0, (0.35, 0.02, 0.0)), (0.35, (1.0, 0.16, 0.01)), (0.7, (1.0, 0.55, 0.06)), (1.0, (1.0, 0.92, 0.6))])
    edge = g.maprange(g.math('ABSOLUTE', g.sub(uy, 0.5)), 0.5, 0.2, 0.0, 1.0)
    a = g.mul(g.mul(g.maprange(ux, 1.0, 0.55, 0.0, 1.0), edge), g.maprange(n, 0.3, 0.6, 0.4, 1.0))
    g.surface(g.over(g.mul(a, alpha), g.emission(col, strength)))
    return m


def throat_material():
    m, g = kit.material('DragonThroat')
    t = g.uniform(lambda f: f / kit.FPS, 'time')
    r = g.uniform(roar, 'roar')
    n = g.noise(g.coords('Object'), scale=2.0, detail=4, w=g.mul(t, 2.0))
    col = g.ramp(n, [(0.2, (0.6, 0.03, 0.0)), (0.6, (1.0, 0.38, 0.03)), (0.9, (1.0, 0.85, 0.4))])
    g.surface(g.emission(col, g.add(3.0, g.mul(r, 25.0))))
    return m


# ============================================================================================ the dragon
class Dragon:
    def __init__(self):
        self.skin = kit.MeshSlot('DragonSkin', [skin_material()], smooth=True, shadow=True, subdiv=2)
        self.bone = kit.MeshSlot('DragonBone', [bone_material()], smooth=True, shadow=True)
        self.eyes = kit.MeshSlot('DragonEyes', [eye_material()], smooth=True, shadow=False)
        self.flame = kit.MeshSlot('DragonFlames', [strand_material('DragonMane', 9.0, 0.85)], smooth=False, shadow=False)
        self.whisk = kit.MeshSlot('DragonWhiskers', [strand_material('DragonWhisker', 14.0, 1.0)], smooth=True, shadow=False)
        self.throat = kit.MeshSlot('DragonThroat', [throat_material()], smooth=True, shadow=False)
        self.glow = [kit.light(f'DragonGlow{i}', 'POINT', 0, (1.0, 0.38, 0.08), 3.0, (0, 0, -500), shadow=False) for i in range(3)]
        self.mouth_light = kit.light('MouthGlow', 'POINT', 0, (1.0, 0.5, 0.12), 1.0, (0, 0, -500), shadow=False)
        self.head_loops = head_loops()
        self.eye_geo = eye_spheres()
        self.horn_geo = horns()
        self._shown = False
        log('dragon: built')

    # -------------------------------------------------------------------------------------- per frame
    def update(self, ctx):
        f = ctx.f
        if not visible(f):
            if self._shown:
                for s in (self.skin, self.bone, self.eyes, self.flame, self.whisk, self.throat):
                    s.clear()
                for L in self.glow + [self.mouth_light]:
                    L.data.energy = 0
                self._shown = False
            return
        S, Tn, Nn, Bn = spine(f)
        ctx.share['dragon_spine'] = (S, Tn, Nn, Bn)
        o, hx, hy, hz = head_frame(f, ctx.cam_pos)
        jaw_open = math.radians(6 + 40 * roar(f))

        skin = Builder()
        # body rings
        u = np.arange(RINGS) / (RINGS - 1)
        r = radius(u)
        squash = lambda s: np.where(s < 0, 0.84, 1.0) + 0.06 * np.exp(-((s - 1.0) / 0.25) ** 2)
        rings = kit.ring_points(S, Nn, Bn, r, r, SEG, squash=squash)
        V, F, UV = kit.loft(rings, cap_start=False, cap_end=True)
        skin.add(V, F, UV)
        # head: loops into world space; its first loop sits on the neck
        H = to_world(self.head_loops, o, hx, hy, hz)
        Vh, Fh, UVh = kit.loft(H, cap_start=False, cap_end=True, u_scale=0.15)
        UVh[:, 0] = UVh[:, 0] * -1.0 + 0.0
        skin.add(Vh, Fh, UVh)
        # jaw
        J = to_world(jaw_loops(jaw_open), o, hx, hy, hz)
        Vj, Fj, UVj = kit.loft(J, cap_start=True, cap_end=True, u_scale=0.12)
        skin.add(Vj, Fj, UVj)
        # legs (tubes go on the skin; claws on the bone mesh)
        bone = Builder()
        for ring, ph in ((FRONT_LEG, 0.0), (REAR_LEG, 1.9)):
            for side, sp in ((1, 0.0), (-1, math.pi)):
                tubes, claws = leg(S, Tn, Nn, Bn, ring, side, f, ph + sp)
                for pts, rad in tubes:
                    v, fc, uvv = kit.tube(pts, rad, S=8)
                    skin.add(v, fc, uvv * np.array([0.05, 1.0]))
                for base, tip, rad in claws:
                    v, fc = cone(base, tip, rad)
                    bone.add(v, fc, np.tile([[0.8, 0.5]], (len(v), 1)))
        Vs, Fs, UVs = skin.arrays()
        self.skin.set(Vs, Fs, uv=UVs, static=True)

        # horns and teeth
        for pts, rad in self.horn_geo:
            v, fc, uvv = kit.tube(to_world(pts, o, hx, hy, hz), rad, S=7)
            bone.add(v, fc, uvv)
        for base, tip, rad in teeth(jaw_open):
            v, fc = cone(to_world(base, o, hx, hy, hz), to_world(tip, o, hx, hy, hz), rad * HEAD_SCALE)
            bone.add(v, fc, np.tile([[0.0, 0.5]], (len(v), 1)))
        Vb, Fb, UVb = bone.arrays()
        self.bone.set(Vb, Fb, uv=UVb, static=True)

        # eyes
        Ve, Fe, UVe = self.eye_geo
        self.eyes.set(to_world(Ve, o, hx, hy, hz), Fe, uv=UVe, static=True)

        # throat glow: a sheet between palate and tongue, seen when the jaw opens
        xs = np.linspace(1.2, 8.4, 6)
        top = np.stack([xs, np.zeros_like(xs), np.interp(xs, HEAD_ST, HEAD_BOT) * HEAD_SCALE + 0.3], 1)
        bot = _hinge(np.stack([xs, np.zeros_like(xs), np.full_like(xs, -0.25)], 1) * HEAD_SCALE, jaw_open)
        th = Builder()
        for side in (-0.55, 0.55):
            a = top + np.array([0, side, 0])
            b = bot + np.array([0, side, 0])
            pts = np.vstack([to_world(a, o, hx, hy, hz), to_world(b, o, hx, hy, hz)])
            n = len(xs)
            th.add(pts, [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)])
        Vt, Ft, _ = th.arrays()
        self.throat.set(Vt, Ft, static=True)

        # mane, crest, beard: flame strands
        self.flame.set(*self._strands(f, S, Tn, Nn, Bn, o, hx, hy, hz), static=False)
        # whiskers stream from the snout back along the path the head has flown
        self.whisk.set(*self._whiskers(f, S, Nn, Bn, o, hx, hy, hz), static=True)

        # lights that travel with it
        fl = fire_level(f)
        for i, L in enumerate(self.glow):
            k = [8, 40, 90][i]
            L.location = tuple(S[k] - Bn[k] * (float(radius(k / (RINGS - 1))) + 7.0))
            L.data.energy = 6.0e3 * fl * (1 - 0.25 * i)
        m, d, _ = mouth(f, ctx.cam_pos)
        self.mouth_light.location = tuple(m + d * 2.0)
        self.mouth_light.data.energy = 2.2e4 * roar(f)
        self._shown = True

    # -------------------------------------------------------------------------------------- flames on the body
    def _strands(self, f, S, Tn, Nn, Bn, o, hx, hy, hz):
        b = Builder()
        g = np.random.default_rng(5)

        def ribbon(pts, width, side_vec):
            n = len(pts)
            w = np.linspace(width, width * 0.25, n)[:, None]
            L_ = pts - side_vec * w * 0.5
            R_ = pts + side_vec * w * 0.5
            V = np.vstack([L_, R_])
            F = [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)]
            UV = np.vstack([np.stack([np.linspace(0, 1, n), np.zeros(n)], 1), np.stack([np.linspace(0, 1, n), np.ones(n)], 1)])
            b.add(V, F, UV)

        # dorsal crest: flame fins along the spine, leaning back
        for i in range(6, int(RINGS * 0.92), 3):
            u = i / (RINGS - 1)
            rr = float(radius(u))
            root = S[i] + Bn[i] * rr * 0.9
            hgt = rr * (1.0 + 0.35 * math.sin(f * 0.4 + i))
            tip = root + Bn[i] * hgt - Tn[i] * hgt * 0.8 + Nn[i] * 0.25 * math.sin(f * 0.3 + i * 0.7)
            pts = np.array([root + (tip - root) * s + Bn[i] * 0.15 * math.sin(s * 3 + f * 0.5) * s for s in np.linspace(0, 1, 5)])
            ribbon(pts, rr * 0.9, Tn[i])
        # mane: big flames from the back of the head and down the neck
        for k in range(16):
            i = min(RINGS - 1, int(k * 1.6))
            rr = float(radius(i / (RINGS - 1)))
            a = math.radians(70 + 40 * math.sin(k * 2.3))
            root = S[i] + (Nn[i] * math.cos(a) + Bn[i] * math.sin(a)) * rr * 0.9
            ln = 3.5 + 1.6 * math.sin(k * 1.7)
            sway = math.sin(f * 0.35 + k)
            pts = np.array([root + (Bn[i] * 0.8 - Tn[i] * 0.9 + Nn[i] * 0.3 * sway) * ln * s + Bn[i] * 0.3 * math.sin(s * 4 + f * 0.6) for s in np.linspace(0, 1, 6)])
            ribbon(pts, 1.3, Tn[i])
        # beard under the jaw
        for k in range(5):
            root = to_world(np.array([6.0 + k * 0.5, (k - 2) * 0.25, -1.0]) * HEAD_SCALE, o, hx, hy, hz)
            pts = np.array([root + (-hz * 0.7 - hx * 0.8) * 2.4 * s + hy * 0.2 * math.sin(f * 0.4 + k + s * 3) for s in np.linspace(0, 1, 5)])
            ribbon(pts, 0.5, hx)
        # tail flame
        tail = S[-1]
        pts = np.array([tail - Tn[-1] * 4.0 * s + Bn[-1] * math.sin(f * 0.4 + s * 3) * 0.8 * s for s in np.linspace(0, 1, 6)])
        ribbon(pts, 2.2, Bn[-1])
        V, F, UV = b.arrays()
        return V, F, UV

    def _whiskers(self, f, S, Nn, Bn, o, hx, hy, hz):
        b = Builder()
        for side in (-1, 1):
            root = to_world(np.array([8.9, side * 0.75, 0.35]) * HEAD_SCALE, o, hx, hy, hz)
            pts = [root]
            for j in range(1, 30):
                i = min(RINGS - 1, j * 2)
                fall = j / 29
                wave = math.sin(f * 0.17 + j * 0.42 + side) * 0.7 * fall
                pts.append(S[i] + Nn[i] * side * (1.9 + 3.0 * fall + wave) + Bn[i] * (0.6 - 1.4 * fall))
            pts = np.array(pts)
            v, fc, uvv = kit.tube(pts, np.linspace(0.12, 0.03, len(pts)), S=6)
            uvv = np.vstack([np.stack([np.repeat(np.linspace(0, 1, len(pts)), 6), np.tile(np.arange(6) / 6, len(pts))], 1),
                             [[0.0, 0.5], [1.0, 0.5]]])
            b.add(v, fc, uvv)
        V, F, UV = b.arrays()
        return V, F, UV


DRAGON = None


def build():
    global DRAGON
    DRAGON = Dragon()
    kit.register(10, 'dragon', DRAGON.update)
    return DRAGON
