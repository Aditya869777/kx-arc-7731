"""
fire.py - every flame, spark, ember, cinder and puff of smoke in the film.

A particle engine with no simulation state: each particle is born at a known moment (birth frames are a fixed grid,
k / rate), its randoms are hashes of its index, and its position at any age is a closed-form function of its birth
state - velocity with exponential drag, gravity or buoyancy, and curl-noise swirl that grows with age. So frame 637
renders the same whether it is rendered first, last, alone, or on another machine.

Particles are drawn the way real-time and film VFX draw them:
  flames    camera-facing sprites with a procedural flame (a teardrop torn by noise), hot white-yellow when young,
            orange, then deep red as they age; additive, so they glow and never cut holes
  sparks    camera-facing streaks along their velocity, bright head and fading tail (they read as motion blur)
  embers    small soft dots that drift and twinkle
  smoke     large soft sprites, alpha-blended and lit by the fire under them, sorted far-to-near
  bombs     tumbling glowing lumps of lava with a trail

Emitters: the dragon's burning body (flames, sparks, embers), its breath, the eruption (lava bombs, a spark fountain,
a smoke burst, a ring of dust racing down the flanks), the crater's steady fountain, sparks spitting from the ground
cracks around C, and the newborn jhumka (molten drips, sparks, steam as it cools).
"""
import math
import numpy as np
import bpy

import kit
from kit import T, END, clamp, smoothstep, bell, hash01, hash_normal, log, norm
import terrain
import dragon

# Set by the director: f -> (centre, width, height) of the jhumka, so its drips start on its real edge.
JHUMKA_POSE = None


# ============================================================================================ the engine
class Emitter:
    """Particles born at frames t0 + k / rate (k = 0, 1, 2 ...), accepted by `accept(b)` (0..1 per birth)."""

    def __init__(self, name, seed, rate, t0, t1, life, spawn, drag=0.0, gravity=0.0, swirl=0.0, accept=None):
        self.name, self.seed, self.rate = name, seed, float(rate)
        self.t0, self.t1 = float(t0), float(t1)
        self.life = life
        self.spawn = spawn
        self.drag, self.gravity, self.swirl = drag, gravity, swirl
        self.accept = accept

    def alive(self, f):
        lo = max(self.t0, f - self.life[1])
        hi = min(self.t1, f)
        if hi < lo:
            return None
        k = np.arange(math.ceil((lo - self.t0) * self.rate), math.floor((hi - self.t0) * self.rate) + 1)
        if len(k) == 0:
            return None
        b = self.t0 + k / self.rate
        life = self.life[0] + (self.life[1] - self.life[0]) * hash01(k, self.seed, 1)
        age = f - b
        keep = (age >= 0) & (age < life)
        if self.accept is not None:
            acc = np.array([self.accept(x) for x in b])
            keep &= hash01(k, self.seed, 2) < acc
        if not keep.any():
            return None
        k, b, life, age = k[keep], b[keep], life[keep], age[keep]
        return k, b, age, life

    def state(self, f):
        """Positions, velocities, normalised ages and per-particle randoms of everything alive at f."""
        a = self.alive(f)
        if a is None:
            return None
        k, b, age, life = a
        R = {i: hash01(k, self.seed, 10 + i) for i in range(8)}
        p0, v0 = self.spawn(b, k, R)
        P = self._at(p0, v0, age, k)
        Pp = self._at(p0, v0, np.maximum(age - 0.8, 0), k)
        vel = (P - Pp) / 0.8
        return dict(P=P, V=vel, age=age / life, rnd=R[0], k=k, b=b, r=R)

    def _at(self, p0, v0, age, k):
        a = age[:, None]
        if self.drag > 0:
            tau = (1 - np.exp(-self.drag * a)) / self.drag
        else:
            tau = a
        P = p0 + v0 * tau + np.array([0.0, 0.0, 0.5 * self.gravity]) * a * a
        if self.swirl > 0:
            c = kit.curl3(p0 + np.array([0.0, 0.0, 1.0]) * a * 0.5, t=0.0, scale=0.06, seed=self.seed)
            P = P + c * (self.swirl * a ** 1.3)
        return P


def _by_birth(b, fn):
    """Group particles by (quarter-frame) birth time and call fn(birth, index_array) per group - dragon lookups."""
    key = np.round(b * 4) / 4
    out = {}
    for kb in np.unique(key):
        out[kb] = np.nonzero(key == kb)[0]
    return out


def _dragon_surface(b, R, lift=1.0, ubias=1.4, umax=0.95):
    """Spawn points on the dragon's skin at each particle's birth time."""
    n = len(b)
    P = np.zeros((n, 3))
    N = np.zeros((n, 3))
    Tn = np.zeros((n, 3))
    u = (R[1] ** ubias) * umax
    ang = R[2] * 2 * np.pi
    for kb, idx in _by_birth(b, None).items():
        p, t, nn = dragon.surface_points(kb, u[idx], ang[idx], lift)
        P[idx], Tn[idx], N[idx] = p, t, nn
    return P, Tn, N, u


# ============================================================================================ spawners
def spawn_body_flames(b, k, R):
    P, Tn, N, u = _dragon_surface(b, R, lift=0.85)
    v = N * (0.06 + 0.1 * R[3])[:, None] + np.array([0, 0, 0.05]) + np.stack([hash_normal(k, 31), hash_normal(k, 32), hash_normal(k, 33)], 1) * 0.03
    return P, v


def spawn_body_sparks(b, k, R):
    P, Tn, N, u = _dragon_surface(b, R, lift=1.05)
    v = N * (0.2 + 0.35 * R[3])[:, None] - Tn * (0.1 + 0.25 * R[4])[:, None] + np.stack([hash_normal(k, 41), hash_normal(k, 42), hash_normal(k, 43)], 1) * 0.12
    return P, v


def spawn_body_embers(b, k, R):
    P, Tn, N, u = _dragon_surface(b, R, lift=1.2)
    v = N * 0.05 + np.array([0, 0, 0.03]) + np.stack([hash_normal(k, 51), hash_normal(k, 52), hash_normal(k, 53)], 1) * 0.04
    return P, v


def spawn_breath(b, k, R):
    n = len(b)
    P = np.zeros((n, 3))
    V = np.zeros((n, 3))
    cam = CAMERA_POS[0]
    for kb, idx in _by_birth(b, None).items():
        m, d, up = dragon.mouth(kb, cam(kb) if cam else None)
        side = norm(np.cross(d, up))
        spread = 0.16 + 0.1 * R[5][idx]
        a = R[2][idx] * 2 * np.pi
        cone = norm(d[None] + (side[None] * np.cos(a)[:, None] + up[None] * np.sin(a)[:, None]) * (spread * np.sqrt(R[1][idx]))[:, None])
        speed = 2.4 + 1.4 * R[3][idx]
        P[idx] = m + cone * 0.3
        V[idx] = cone * speed[:, None]
    return P, V


def _crater_point(R, rad):
    a = R[2] * 2 * np.pi
    r = np.sqrt(R[1]) * rad
    return np.stack([r * np.cos(a), r * np.sin(a), np.full(len(a), terrain.CRATER_FLOOR + 1.5)], 1), a


def spawn_bombs(b, k, R):
    P, a = _crater_point(R, 5.0)
    up = 2.1 + 1.6 * R[3]
    out = 0.35 + 1.0 * R[4]
    V = np.stack([np.cos(a) * out, np.sin(a) * out, up], 1)
    return P, V


def spawn_fountain(b, k, R):
    P, a = _crater_point(R, 6.0)
    up = 1.2 + 2.0 * R[3]
    out = 0.15 + 0.9 * R[4]
    V = np.stack([np.cos(a) * out, np.sin(a) * out, up], 1)
    return P, V


def spawn_smoke_burst(b, k, R):
    P, a = _crater_point(R, 7.0)
    V = np.stack([np.cos(a) * (0.2 + 0.4 * R[4]), np.sin(a) * (0.2 + 0.4 * R[4]), 0.7 + 0.8 * R[3]], 1)
    return P, V


def spawn_dust_ring(b, k, R):
    a = R[2] * 2 * np.pi
    r = terrain.CRATER_R + 3.0
    x, y = r * np.cos(a), r * np.sin(a)
    P = np.stack([x, y, terrain.height(x, y) + 1.5], 1)
    speed = 1.1 + 0.8 * R[3]
    V = np.stack([np.cos(a) * speed, np.sin(a) * speed, -0.35 * speed], 1)
    return P, V


def spawn_crater_sparks(b, k, R):
    P, a = _crater_point(R, 4.0)
    V = np.stack([np.cos(a) * 0.3 * R[4], np.sin(a) * 0.3 * R[4], 0.7 + 1.0 * R[3]], 1)
    return P, V


GROUND_VENTS = None


def ground_vents():
    global GROUND_VENTS
    if GROUND_VENTS is None:
        g = kit.rng('ground_vents')
        pts = []
        for i in range(14):
            x = terrain.C[0] * 0.62 + g.normal(0, 12)
            y = terrain.C[1] * 0.62 + g.normal(0, 12)
            pts.append([x, y, float(terrain.height(x, y)) + 0.2])
        GROUND_VENTS = np.array(pts)
    return GROUND_VENTS


def spawn_ground_sparks(b, k, R):
    vents = ground_vents()
    i = (R[1] * len(vents)).astype(int) % len(vents)
    P = vents[i] + np.stack([R[2] - 0.5, R[3] - 0.5, np.zeros(len(b))], 1) * 0.8
    V = np.stack([(R[4] - 0.5) * 0.4, (R[5] - 0.5) * 0.4, 0.5 + 0.9 * R[6]], 1)
    return P, V


def _jhumka_edge(b, R, bottom=True):
    n = len(b)
    P = np.zeros((n, 3))
    for i in range(n):
        pose = JHUMKA_POSE(b[i]) if JHUMKA_POSE else (np.array([0, 0, 50.0]), 10.0, 12.0, np.array([1.0, 0, 0]))
        c, w, h, right = pose
        x = (R[1][i] - 0.5) * w * 0.85
        z = -h * 0.5 + 0.6 if bottom else (R[2][i] - 0.5) * h
        P[i] = c + right * x + np.array([0.0, 0.0, z])
    return P


def spawn_drips(b, k, R):
    P = _jhumka_edge(b, R, True)
    V = np.stack([(R[3] - 0.5) * 0.05, (R[4] - 0.5) * 0.05, -0.05 - 0.05 * R[5]], 1)
    return P, V


def spawn_jhumka_sparks(b, k, R):
    P = _jhumka_edge(b, R, False)
    a = R[3] * 2 * np.pi
    V = np.stack([np.cos(a) * (0.3 + 0.5 * R[4]), np.sin(a) * (0.3 + 0.5 * R[4]), 0.3 + 0.6 * R[5]], 1)
    return P, V


def spawn_steam(b, k, R):
    P = _jhumka_edge(b, R, False)
    V = np.stack([(R[3] - 0.5) * 0.1, (R[4] - 0.5) * 0.1, 0.18 + 0.15 * R[5]], 1)
    return P, V


CAMERA_POS = [None]          # set by the director: f -> camera position (breath turns with the head's snarl)


# ---- the pyroclastic flow: an avalanche of hot ash pouring over the rim toward the camera's side, hugging the slope
PYRO_SIDE = (-2.35, -1.55)    # the range of angles on the rim it pours over (south-west, toward the camera)


def spawn_pyro(b, k, R):
    a = PYRO_SIDE[0] + (PYRO_SIDE[1] - PYRO_SIDE[0]) * R[2]
    r = terrain.CRATER_R + 2.0
    x, y = r * np.cos(a), r * np.sin(a)
    P = np.stack([x, y, terrain.height(x, y) + 2.0], 1)
    speed = 0.9 + 0.7 * R[3]
    V = np.stack([np.cos(a) * speed, np.sin(a) * speed, np.zeros(len(b))], 1)
    return P, V


def hug_ground(P, lift):
    """Keep particles on the slope: the flow rolls down the mountain instead of flying off it."""
    ground = terrain.height(P[:, 0], P[:, 1])
    P = P.copy()
    P[:, 2] = np.maximum(P[:, 2] * 0.15 + (ground + lift) * 0.85, ground + lift * 0.6)
    return P


# ---- a ring of fire racing across the magma as the dragon breaks through it
def spawn_magma_ring(b, k, R):
    a = R[2] * 2 * np.pi
    r = 1.0 + (b - (T['erupt'] - 3)) * 1.4
    r = np.minimum(r, terrain.CRATER_R)
    P = np.stack([r * np.cos(a), r * np.sin(a), np.full(len(b), terrain.CRATER_FLOOR + 0.8)], 1)
    V = np.stack([np.cos(a) * 0.3, np.sin(a) * 0.3, 0.4 + 0.5 * R[3]], 1)
    return P, V


# ============================================================================================ materials
def flame_material(name='Flame', strength=3.0):
    m, g = kit.material(name, blended=True)
    uv = g.out(g.node('ShaderNodeUVMap'), 'UV')
    t = g.uniform(lambda f: f / kit.FPS, 'time')
    age = g.attr('age')
    rnd = g.attr('rnd')
    gain = g.attr('gain')
    ux, uy, uz = g.sep(uv)
    cx, cy = g.sub(ux, 0.5), g.sub(uy, 0.42)
    d = g.vmath('LENGTH', g.comb(cx, g.mul(cy, 0.78), 0.0))
    nv = g.comb(g.add(g.mul(ux, 2.6), g.mul(rnd, 17.0)), g.sub(g.mul(uy, 2.6), g.mul(t, 1.8)), 0.0)
    n = g.noise(nv, scale=1.6, detail=6, rough=0.6, distortion=0.9, w=g.add(g.mul(t, 1.3), g.mul(rnd, 9.0)))
    torn = g.add(d, g.mul(g.sub(n, 0.5), 0.42))
    shape = g.maprange(torn, 0.5, 0.08, 0.0, 1.0)
    life = g.math('POWER', g.sub(1.0, age), 1.3)
    heat = g.mul(shape, life)
    col = g.ramp(heat, [(0.0, (0.0, 0.0, 0.0)), (0.12, (0.45, 0.02, 0.0)), (0.35, (1.0, 0.18, 0.01)),
                        (0.62, (1.0, 0.52, 0.06)), (0.85, (1.0, 0.86, 0.45)), (1.0, (1.0, 0.97, 0.85))])
    g.surface(g.additive(col, g.mul(g.mul(shape, gain), strength)))
    return m


def smoke_material():
    m, g = kit.material('Smoke', blended=True)
    uv = g.out(g.node('ShaderNodeUVMap'), 'UV')
    t = g.uniform(lambda f: f / kit.FPS, 'time')
    age = g.attr('age')
    rnd = g.attr('rnd')
    gain = g.attr('gain')
    ux, uy, uz = g.sep(uv)
    d = g.vmath('LENGTH', g.comb(g.sub(ux, 0.5), g.sub(uy, 0.5), 0.0))
    n = g.noise(g.comb(g.add(g.mul(ux, 2.0), g.mul(rnd, 13.0)), g.mul(uy, 2.0), 0.0), scale=1.4, detail=7, rough=0.62,
                w=g.add(g.mul(t, 0.25), g.mul(rnd, 5.0)))
    shape = g.maprange(g.add(d, g.mul(g.sub(n, 0.5), 0.55)), 0.5, 0.12, 0.0, 1.0)
    fade_in = g.maprange(age, 0.0, 0.12, 0.0, 1.0)
    fade_out = g.math('POWER', g.sub(1.0, age), 0.6)
    a = g.mul(g.mul(g.mul(shape, fade_in), fade_out), g.mul(gain, 0.62))
    lit = g.node('ShaderNodeBsdfDiffuse', Color=(0.06, 0.055, 0.05))
    glow = g.emission((1.0, 0.32, 0.06), g.mul(g.math('POWER', g.sub(1.0, age), 4.0), 3.5))
    ad = g.node('ShaderNodeAddShader')
    g.feed(ad.inputs[0], lit)
    g.feed(ad.inputs[1], glow)
    g.surface(g.over(a, ad.outputs[0]))
    return m


def steam_material():
    m, g = kit.material('Steam', blended=True)
    uv = g.out(g.node('ShaderNodeUVMap'), 'UV')
    age = g.attr('age')
    rnd = g.attr('rnd')
    ux, uy, uz = g.sep(uv)
    d = g.vmath('LENGTH', g.comb(g.sub(ux, 0.5), g.sub(uy, 0.5), 0.0))
    n = g.noise(g.comb(g.add(ux, rnd), uy, 0.0), scale=3.0, detail=5)
    shape = g.maprange(g.add(d, g.mul(g.sub(n, 0.5), 0.5)), 0.5, 0.1, 0.0, 1.0)
    a = g.mul(g.mul(shape, g.maprange(age, 0.0, 0.2, 0.0, 1.0)), g.mul(g.sub(1.0, age), 0.12))
    g.surface(g.over(a, g.node('ShaderNodeBsdfDiffuse', Color=(0.85, 0.82, 0.8))))
    return m


def spark_material(name='Spark', strength=12.0):
    m, g = kit.material(name, blended=True)
    uv = g.out(g.node('ShaderNodeUVMap'), 'UV')
    heat = g.attr('heat')
    ux, uy, uz = g.sep(uv)
    across = g.maprange(g.math('ABSOLUTE', g.sub(uy, 0.5)), 0.5, 0.0, 0.0, 1.0)
    along = g.math('POWER', ux, 1.6)
    core = g.mul(g.mul(across, across), along)
    col = g.ramp(heat, [(0.0, (0.6, 0.06, 0.0)), (0.4, (1.0, 0.35, 0.03)), (0.75, (1.0, 0.72, 0.25)), (1.0, (1.0, 0.95, 0.8))])
    g.surface(g.additive(col, g.mul(g.mul(core, heat), strength)))
    return m


def ember_material():
    m, g = kit.material('Ember', blended=True)
    uv = g.out(g.node('ShaderNodeUVMap'), 'UV')
    heat = g.attr('heat')
    ux, uy, uz = g.sep(uv)
    d = g.vmath('LENGTH', g.comb(g.sub(ux, 0.5), g.sub(uy, 0.5), 0.0))
    dot = g.math('POWER', g.maprange(d, 0.5, 0.0, 0.0, 1.0), 2.2)
    col = g.ramp(heat, [(0.0, (0.7, 0.08, 0.0)), (0.6, (1.0, 0.4, 0.04)), (1.0, (1.0, 0.85, 0.5))])
    g.surface(g.additive(col, g.mul(g.mul(dot, heat), 9.0)))
    return m


def bomb_material():
    m, g = kit.material('LavaBomb')
    co = g.coords('Object')
    cr = g.voronoi(co, scale=1.8, feature='DISTANCE_TO_EDGE', out='Distance')
    seam = g.maprange(cr, 0.0, 0.08, 1.0, 0.0)
    col = g.ramp(seam, [(0.0, (0.0, 0.0, 0.0)), (0.4, (1.0, 0.22, 0.02)), (1.0, (1.0, 0.8, 0.35))])
    bs = g.node('ShaderNodeBsdfPrincipled', **{'Base Color': (0.02, 0.012, 0.01), 'Roughness': 0.7,
                                               'Emission Color': col, 'Emission Strength': 8.0})
    g.surface(bs)
    return m


# ============================================================================================ drawing
class Layer:
    """One mesh object for one kind of particle, rewritten every frame."""

    def __init__(self, name, mat):
        self.slot = kit.MeshSlot(name, [mat], smooth=False, shadow=False)

    def sprites(self, ctx, P, size, attrs, rot=None, sort=False):
        if len(P) == 0:
            self.slot.clear()
            return
        if sort:
            d = np.linalg.norm(P - ctx.cam_pos, axis=1)
            o = np.argsort(-d)
            P, size = P[o], size[o]
            rot = rot[o] if rot is not None else None
            attrs = {k: v[o] for k, v in attrs.items()}
        V, F, UV = kit.billboards(P, size, ctx.cam_right, ctx.cam_up, rot=rot)
        self.slot.set(V, F, uv=UV, attrs={k: np.repeat(v, 4) for k, v in attrs.items()})

    def streaks(self, ctx, P0, P1, width, attrs):
        if len(P0) == 0:
            self.slot.clear()
            return
        V, F, UV = kit.streaks(P0, P1, width, ctx.cam_pos)
        self.slot.set(V, F, uv=UV, attrs={k: np.repeat(v, 4) for k, v in attrs.items()})


def _cat(states):
    states = [s for s in states if s is not None]
    if not states:
        return None
    out = {}
    for key in ('P', 'V', 'age', 'rnd'):
        out[key] = np.concatenate([s[key] for s in states], 0)
    out['src'] = np.concatenate([np.full(len(s['P']), i) for i, s in enumerate(states)])
    return out


# ============================================================================================ the fire
class Fire:
    def __init__(self):
        dv = lambda b: 1.0 if dragon.visible(b) else 0.0
        burst = lambda b: float(0.55 + 0.45 * bell(b, T['erupt'] + 8, 20)) * dv(b)
        e = T['erupt']
        self.em = dict(
            body_flames=Emitter('body_flames', 1, 70, e - 2, T['sky_end'] + 10, (9, 20), spawn_body_flames,
                                drag=0.08, gravity=0.004, swirl=0.35, accept=burst),
            body_sparks=Emitter('body_sparks', 2, 150, e - 2, T['sky_end'] + 10, (14, 38), spawn_body_sparks,
                                drag=0.05, gravity=-0.006, swirl=0.25, accept=dv),
            body_embers=Emitter('body_embers', 3, 30, e - 2, T['sky_end'] + 10, (40, 90), spawn_body_embers,
                                drag=0.04, gravity=0.003, swirl=0.6, accept=dv),
            breath=Emitter('breath', 4, 90, e, T['sky_end'], (10, 22), spawn_breath, drag=0.07, gravity=0.012, swirl=0.4,
                           accept=lambda b: clamp((dragon.roar(b) - 0.12) * 1.6)),
            breath_sparks=Emitter('breath_sparks', 5, 120, e, T['sky_end'], (10, 26), spawn_breath, drag=0.05, gravity=-0.01,
                                  swirl=0.3, accept=lambda b: clamp((dragon.roar(b) - 0.12) * 1.6)),
            bombs=Emitter('bombs', 6, 4, e - 6, e + 26, (50, 80), spawn_bombs, gravity=-0.06),
            fountain=Emitter('fountain', 7, 260, e - 4, e + 40, (15, 45), spawn_fountain, drag=0.01, gravity=-0.03,
                             accept=lambda b: float(clamp(1.2 - (b - e) / 40.0))),
            smoke_burst=Emitter('smoke_burst', 8, 8, e - 2, e + 60, (60, 120), spawn_smoke_burst, drag=0.03, gravity=0.004,
                                swirl=1.2),
            dust_ring=Emitter('dust_ring', 9, 60, e + 1, e + 5, (40, 70), spawn_dust_ring, drag=0.045, gravity=0.002, swirl=0.8),
            crater_sparks=Emitter('crater_sparks', 10, 18, 1, END, (20, 40), spawn_crater_sparks, drag=0.02, gravity=-0.02,
                                  accept=lambda b: float(1 - 0.75 * bell(b, (T['rim'] + T['back']) / 2, 30) - 0.6 * smoothstep(T['rise'], T['title'], b))),
            crater_flames=Emitter('crater_flames', 11, 6, 1, END, (16, 30), spawn_crater_sparks, drag=0.05, gravity=0.006,
                                  swirl=0.5, accept=lambda b: float(max(0.0, 1 - smoothstep(T['back'] - 10, T['rise'], b) - 0.8 * bell(b, T['rim'] + 10, 30)))),
            ground_sparks=Emitter('ground_sparks', 12, 12, T['base'] - 20, END, (18, 34), spawn_ground_sparks, drag=0.03,
                                  gravity=-0.02, swirl=0.15, accept=lambda b: float(1 - 0.7 * smoothstep(T['back'], T['rise'], b))),
            drips=Emitter('drips', 13, 5, T['rise'] + 4, END, (25, 40), spawn_drips, gravity=-0.012,
                          accept=lambda b: float(1 - smoothstep(T['title'], T['end'], b) * 0.7)),
            jh_sparks=Emitter('jh_sparks', 14, 26, T['rise'], END, (15, 35), spawn_jhumka_sparks, drag=0.05, gravity=-0.008,
                              accept=lambda b: float(1 - 0.75 * smoothstep(T['rise'] + 30, T['end'], b))),
            steam=Emitter('steam', 15, 3, T['rise'] + 20, END, (40, 70), spawn_steam, drag=0.02, gravity=0.002, swirl=0.4),
            pyro=Emitter('pyro', 16, 10, e + 6, e + 70, (50, 90), spawn_pyro, drag=0.025, gravity=0.0, swirl=1.4),
            magma_ring=Emitter('magma_ring', 17, 50, e - 3, e + 6, (12, 24), spawn_magma_ring, drag=0.06, gravity=0.01,
                               swirl=0.3),
        )
        self.counts = {}
        self.flames = Layer('Flames', flame_material())
        self.smoke = Layer('SmokeSprites', smoke_material())
        self.steam = Layer('SteamSprites', steam_material())
        self.sparks = Layer('Sparks', spark_material())
        self.embers = Layer('Embers', ember_material())
        self.bombs = kit.MeshSlot('LavaBombs', [bomb_material()], smooth=False, shadow=False)
        self.flash = kit.light('EruptFlash', 'POINT', 0, (1.0, 0.45, 0.12), 12.0, (0, 0, terrain.CRATER_FLOOR + 10), shadow=False)
        # light that the fire itself throws: along the breath stream, over the fountain, under the newborn jhumka
        self.breath_light = kit.light('BreathLight', 'POINT', 0, (1.0, 0.5, 0.14), 6.0, (0, 0, -500), shadow=False)
        self.fountain_light = kit.light('FountainLight', 'POINT', 0, (1.0, 0.4, 0.1), 10.0, (0, 0, terrain.CRATER_FLOOR + 25), shadow=False)
        self.jh_light = kit.light('DripLight', 'POINT', 0, (1.0, 0.42, 0.1), 4.0, (0, 0, -500), shadow=False)
        log('fire: 15 emitters')

    # -------------------------------------------------------------------------------------- per frame
    def update(self, ctx):
        f = ctx.f
        S = {k: e.state(f) for k, e in self.em.items()}

        # flames: dragon body, breath, crater
        parts = []
        if S['body_flames'] is not None:
            s = S['body_flames']
            u = s['r'][1] ** 1.4 * 0.95
            base = dragon.radius(u) * (1.6 + 1.6 * s['r'][4])
            parts.append((s, base * (0.45 + 1.0 * s['age'] ** 0.6) * (1 - 0.3 * s['age']), 0.9))
        if S['breath'] is not None:
            s = S['breath']
            parts.append((s, (0.8 + 7.5 * s['age'] ** 0.8) * (0.8 + 0.4 * s['r'][4]), 1.3))
        if S['crater_flames'] is not None:
            s = S['crater_flames']
            parts.append((s, (3.0 + 5.0 * s['age']) * (0.7 + 0.6 * s['r'][4]), 0.8))
        if S['magma_ring'] is not None:
            s = S['magma_ring']
            parts.append((s, (2.5 + 6.0 * s['age'] ** 0.7) * (0.8 + 0.4 * s['r'][4]), 1.2))
        if parts:
            P = np.concatenate([p[0]['P'] for p in parts])
            size = np.concatenate([p[1] for p in parts])
            age = np.concatenate([p[0]['age'] for p in parts])
            rnd = np.concatenate([p[0]['rnd'] for p in parts])
            gain = np.concatenate([np.full(len(p[0]['P']), p[2]) for p in parts])
            rot = rnd * 6.28 + age * (rnd - 0.5) * 2.0
            self.flames.sprites(ctx, P, size, {'age': age, 'rnd': rnd, 'gain': gain}, rot=rot)
        else:
            self.flames.slot.clear()

        # smoke: the eruption burst, the dust ring
        sm = []
        if S['smoke_burst'] is not None:
            s = S['smoke_burst']
            sm.append((s, (8.0 + 26.0 * s['age'] ** 0.7) * (0.7 + 0.6 * s['r'][4]), 1.0))
        if S['dust_ring'] is not None:
            s = S['dust_ring']
            sm.append((s, (5.0 + 14.0 * s['age'] ** 0.6) * (0.7 + 0.6 * s['r'][4]), 0.8))
        if S['pyro'] is not None:
            s = dict(S['pyro'])
            size = (6.0 + 16.0 * s['age'] ** 0.6) * (0.7 + 0.6 * s['r'][4])
            s['P'] = hug_ground(s['P'], size * 0.35)
            sm.append((s, size, 1.1))
        if sm:
            P = np.concatenate([p[0]['P'] for p in sm])
            size = np.concatenate([p[1] for p in sm])
            att = {'age': np.concatenate([p[0]['age'] for p in sm]), 'rnd': np.concatenate([p[0]['rnd'] for p in sm]),
                   'gain': np.concatenate([np.full(len(p[0]['P']), p[2]) for p in sm])}
            self.smoke.sprites(ctx, P, size, att, rot=att['rnd'] * 6.28, sort=True)
        else:
            self.smoke.slot.clear()

        # steam off the cooling jhumka
        if S['steam'] is not None:
            s = S['steam']
            self.steam.sprites(ctx, s['P'] - np.array([0.0, 0.0, 4.0]), (1.5 + 4.0 * s['age']) * (0.7 + 0.6 * s['r'][4]),
                               {'age': s['age'], 'rnd': s['rnd']}, rot=s['rnd'] * 6.28, sort=True)
        else:
            self.steam.slot.clear()

        # sparks: streaks along their velocity
        keys = ('body_sparks', 'breath_sparks', 'fountain', 'crater_sparks', 'ground_sparks', 'jh_sparks', 'drips', 'bombs')
        sp = [S[k] for k in keys]
        widths = {'body_sparks': 0.09, 'breath_sparks': 0.11, 'fountain': 0.13, 'crater_sparks': 0.1, 'ground_sparks': 0.045,
                  'jh_sparks': 0.05, 'drips': 0.12, 'bombs': 0.45}
        P0, P1, Wd, H = [], [], [], []
        for key, s in zip(keys, sp):
            if s is None:
                continue
            tail = {'drips': 1.2, 'bombs': 4.0, 'ground_sparks': 1.2, 'crater_sparks': 1.5}.get(key, 2.2)
            P1.append(s['P'])
            P0.append(s['P'] - s['V'] * tail)
            Wd.append(widths[key] * (1.0 - 0.6 * s['age']) * (0.6 + 0.8 * s['r'][5]))
            H.append(np.clip(1.0 - s['age'] * 0.9, 0.05, 1.0) ** 0.8)
        if P0:
            self.sparks.streaks(ctx, np.concatenate(P0), np.concatenate(P1), np.concatenate(Wd), {'heat': np.concatenate(H)})
        else:
            self.sparks.slot.clear()

        # embers off the dragon
        s = S['body_embers']
        if s is not None:
            tw = 0.55 + 0.45 * np.sin(f * 0.5 + s['rnd'] * 40)
            self.embers.sprites(ctx, s['P'], 0.12 + 0.18 * s['r'][4], {'heat': (1 - s['age']) * tw})
        else:
            self.embers.slot.clear()

        # lava bombs: tumbling lumps
        s = S['bombs']
        if s is not None:
            size = 0.22 + 0.4 * s['r'][4]
            V, F = kit.chunks(s['P'], size, seed=6)
            self.bombs.set(V, F)
        else:
            self.bombs.clear()

        # the eruption flash
        self.flash.data.energy = 4.0e6 * float(bell(f, T['erupt'] + 2, 6)) + 9.0e5 * float(bell(f, T['erupt'] + 14, 14))
        self._fire_lights(S)
        self.counts = {k: (0 if s is None else len(s['P'])) for k, s in S.items()}
        ctx.share['particles'] = sum(self.counts.values())

    def _fire_lights(self, S):
        """Place each fire light at the centroid of the particles that make it, as bright as there are many."""
        for light, keys, per in ((self.breath_light, ('breath',), 300.0), (self.fountain_light, ('fountain', 'bombs'), 120.0),
                                 (self.jh_light, ('drips', 'jh_sparks'), 22.0)):
            pts = [S[k]['P'] for k in keys if S[k] is not None]
            if not pts:
                light.data.energy = 0
                continue
            P = np.concatenate(pts)
            light.location = tuple(P.mean(0) - (np.array([0.0, 0.0, 9.0]) if light is self.jh_light else 0.0))
            light.data.energy = per * min(len(P), 400)

    def report(self):
        """A one-line census of what is alive this frame - for the render log."""
        live = {k: v for k, v in self.counts.items() if v}
        return 'particles: ' + ', '.join(f'{k} {v}' for k, v in sorted(live.items(), key=lambda kv: -kv[1]))


FIRE = None


def build():
    global FIRE
    FIRE = Fire()
    kit.register(40, 'fire', FIRE.update)
    return FIRE
