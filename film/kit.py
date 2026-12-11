"""
kit.py - the machinery every module of the film stands on.

  * the clock: frames, seconds and the shot timeline T that every module reads
  * deterministic randomness: every random number is a pure function of named keys, so any frame renders the same
    on any machine and in any order - the film can be cut into chunks and rendered in parallel
  * shaping: easing curves, bells, pulses, damped springs, flicker
  * Track: keyframed values, centripetal Catmull-Rom between keys, optional easing at the ends
  * polyline maths: arc length, resampling, parallel-transport frames, camera look-at matrices
  * numpy noise: value, gradient (Perlin), fBm, ridged, Worley, curl - vectorised over whole arrays
  * MeshSlot: an object whose geometry is rewritten every frame through Blender's fast foreach_set path
  * geometry builders: lofts, tubes, camera-facing billboards and streaks, small chunks
  * Graph: a compact way to write shader node trees, with uniforms driven from Python every frame
  * the frame loop: modules register update functions in an order; one handler runs them all and logs failures
"""
import bpy
import math
import os
import time
import hashlib
import traceback
import numpy as np
from mathutils import Vector, Matrix

# ============================================================================================ paths, clock, timeline
ROOT = os.environ.get('FILM_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, 'assets')
OUT = os.environ.get('FILM_OUT') or os.path.join(ROOT, 'out')
LOGFILE = os.environ.get('FILM_LOG') or os.path.join(OUT, 'film.log')

FPS = 24
SECONDS = 40
END = FPS * SECONDS            # 960 frames
W, H = 1080, 1920

# The shot timeline, in frames. Every module reads these, so a change of timing moves everything together.
T = dict(
    open=1,          # above a sunset sea of clouds, gliding toward the sun
    tilt=78,         # the camera noses down toward the deck
    dive=112,        # into the cloud (whiteout, wisps streaming past)
    under=168,       # out of the cloud base: the volcano far below
    profile=248,     # slid to the side: the whole mountain in profile
    push=306,        # pushing in, the ground rumbles
    erupt=372,       # the crater bursts and the dragon comes out of it
    climb=402,       # it climbs, roaring
    circle=440,      # it circles the volcano, 180 degrees
    toward=520,      # it turns and comes at the camera
    pass_=566,       # past the lens
    sky=600,         # the camera turns up after it: the sky, the sun
    sky_end=664,
    base=712,        # down at C, the foot of the mountain
    flank=732,       # C -> A, skimming up the flank
    rim=800,         # over the rim: the mouth of the volcano
    back=828,        # pulled back down to C
    rise=852,        # the jhumka rises out of the crater, molten
    title=900,       # the words
    end=END,
)


def sec(frames):
    return frames / FPS


def frames(seconds):
    return seconds * FPS


# ============================================================================================ logging
def log(*parts):
    msg = ' '.join(str(p) for p in parts)
    print('[film]', msg, flush=True)
    try:
        os.makedirs(os.path.dirname(LOGFILE), exist_ok=True)
        with open(LOGFILE, 'a', encoding='utf-8') as fh:
            fh.write(time.strftime('%H:%M:%S ') + msg + '\n')
    except Exception:
        pass


def log_exc(where):
    log(f'ERROR in {where}:\n' + traceback.format_exc())


# ============================================================================================ deterministic randomness
def seed_of(*keys):
    h = hashlib.blake2b(repr(keys).encode('utf-8'), digest_size=8).digest()
    return int.from_bytes(h, 'little')


def rng(*keys):
    """A numpy Generator that always yields the same numbers for the same keys."""
    return np.random.default_rng(seed_of(*keys))


_M32 = np.uint64(0xffffffff)


def _mix32(x):
    x = x & _M32
    x = ((x ^ (x >> np.uint64(16))) * np.uint64(0x7feb352d)) & _M32
    x = ((x ^ (x >> np.uint64(15))) * np.uint64(0x846ca68b)) & _M32
    return (x ^ (x >> np.uint64(16))) & _M32


def hash01(*ints):
    """Vectorised hash of integer arrays (broadcast together) to floats in [0, 1)."""
    h = np.uint64(0x9e3779b9)
    for v in ints:
        a = np.asarray(v).astype(np.int64).astype(np.uint64) & _M32
        h = _mix32(h ^ (a + np.uint64(0x9e3779b9) + ((h << np.uint64(6)) & _M32) + (h >> np.uint64(2))))
    return h.astype(np.float64) / 4294967296.0


def hash_normal(*ints):
    """Vectorised standard-normal numbers from integer keys (Box-Muller on two hashes)."""
    u1 = np.clip(hash01(*ints, 101), 1e-9, 1.0)
    u2 = hash01(*ints, 202)
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2 * np.pi * u2)


# ============================================================================================ shaping
def clamp(x, a=0.0, b=1.0):
    return np.minimum(np.maximum(x, a), b)


def lerp(a, b, t):
    return a + (b - a) * t


def invlerp(a, b, x):
    return clamp((x - a) / (b - a + 1e-12))


def remap(x, a, b, c, d, clip=True):
    t = (x - a) / (b - a + 1e-12)
    if clip:
        t = clamp(t)
    return c + (d - c) * t


def smoothstep(a, b, x):
    t = clamp((x - a) / (b - a + 1e-12))
    return t * t * (3 - 2 * t)


def smootherstep(a, b, x):
    t = clamp((x - a) / (b - a + 1e-12))
    return t * t * t * (t * (t * 6 - 15) + 10)


def ease_in(t, p=3.0):
    return clamp(t) ** p


def ease_out(t, p=3.0):
    return 1 - (1 - clamp(t)) ** p


def ease_inout(t, p=3.0):
    t = clamp(t)
    return np.where(t < 0.5, 0.5 * (2 * t) ** p, 1 - 0.5 * (2 - 2 * t) ** p)


def ease_expo_out(t):
    t = clamp(t)
    return 1 - 2.0 ** (-10 * t)


def ease_back_out(t, s=1.4):
    t = clamp(t) - 1
    return t * t * ((s + 1) * t + s) + 1


EASE = {
    'lin': lambda u: u,
    'in': lambda u: float(ease_in(u, 2.2)),
    'out': lambda u: float(ease_out(u, 2.2)),
    'inout': lambda u: float(ease_inout(u, 2.4)),
    'smooth': lambda u: float(smootherstep(0, 1, u)),
    'expo': lambda u: float(ease_expo_out(u)),
    'back': lambda u: float(ease_back_out(u)),
}


def bell(x, c, w):
    return np.exp(-((x - c) / w) ** 2)


def pulse(x, a, b, ramp_in, ramp_out=None):
    """0 before a, rises over ramp_in, holds, falls over ramp_out ending at b."""
    ramp_out = ramp_in if ramp_out is None else ramp_out
    return smoothstep(a, a + ramp_in, x) * (1 - smoothstep(b - ramp_out, b, x))


def window(f, a, b):
    return 1.0 if a <= f < b else 0.0


def spring(t, freq=2.0, damping=4.0):
    """Unit step response of a damped spring: 0 -> 1 with an overshoot, t in seconds."""
    if t <= 0:
        return 0.0
    return 1.0 - math.exp(-damping * t) * math.cos(2 * math.pi * freq * t)


def flicker(f, seed=0, speed=1.0):
    """A living, never-repeating 0..1 flicker built from incommensurate sines and value noise."""
    x = f * speed
    s = (math.sin(x * 0.37 + seed) * 0.35 + math.sin(x * 0.91 + seed * 1.7) * 0.25 + math.sin(x * 2.3 + seed * 0.3) * 0.15)
    return float(clamp(0.5 + s + 0.25 * (noise1(x * 0.5, seed) - 0.5)))


# ============================================================================================ 1D noise (camera, lights)
def noise1(x, seed=0):
    """Smooth value noise in 1D, 0..1, vectorised."""
    x = np.asarray(x, dtype=np.float64)
    i = np.floor(x).astype(np.int64)
    fr = x - i
    a = hash01(i, seed)
    b = hash01(i + 1, seed)
    u = fr * fr * fr * (fr * (fr * 6 - 15) + 10)
    out = a + (b - a) * u
    return float(out) if out.ndim == 0 else out


def fbm1(x, seed=0, octaves=4, gain=0.5, lac=2.1):
    total, amp, freq, norm = 0.0, 1.0, 1.0, 0.0
    for o in range(octaves):
        total = total + amp * (noise1(np.asarray(x) * freq, seed + 31 * o) - 0.5)
        norm += amp
        amp *= gain
        freq *= lac
    return total / norm


# ============================================================================================ vectors and frames
def v3(x, y=None, z=None):
    if y is None:
        return np.asarray(x, dtype=np.float64).reshape(3)
    return np.array([x, y, z], dtype=np.float64)


def norm(v, axis=-1):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v, axis=axis, keepdims=True)
    return v / np.maximum(n, 1e-12)


def look_at(eye, target, roll=0.0, up=(0.0, 0.0, 1.0)):
    """World matrix for a camera at eye looking at target (Blender cameras look down -Z with +Y up)."""
    eye = v3(eye)
    fwd = norm(v3(target) - eye)
    upv = v3(up)
    if abs(float(np.dot(fwd, upv))) > 0.999:
        upv = v3(0.0, 1.0, 0.0)
    right = norm(np.cross(fwd, upv))
    upc = np.cross(right, fwd)
    if roll:
        c, s = math.cos(roll), math.sin(roll)
        right, upc = right * c + upc * s, upc * c - right * s
    return Matrix(((right[0], upc[0], -fwd[0], eye[0]),
                   (right[1], upc[1], -fwd[1], eye[1]),
                   (right[2], upc[2], -fwd[2], eye[2]),
                   (0.0, 0.0, 0.0, 1.0)))


def basis_from_matrix(m):
    """(position, forward, up, right) of a camera world matrix, as numpy vectors."""
    pos = v3(m.translation)
    right = v3(m.col[0][:3])
    up = v3(m.col[1][:3])
    fwd = -v3(m.col[2][:3])
    return pos, norm(fwd), norm(up), norm(right)


def rotate_about(v, axis, angle):
    """Rodrigues rotation of vectors v (..., 3) about unit axes (..., 3)."""
    v = np.asarray(v, dtype=np.float64)
    k = norm(axis)
    c, s = np.cos(angle), np.sin(angle)
    c = np.asarray(c)[..., None] if np.ndim(c) else c
    s = np.asarray(s)[..., None] if np.ndim(s) else s
    return v * c + np.cross(k, v) * s + k * np.sum(k * v, axis=-1, keepdims=True) * (1 - c)


# ============================================================================================ polylines
def arc_lengths(P):
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)])


def resample(P, spacing, count):
    """count points spaced `spacing` apart along polyline P (starting at P[0]); clamps at the end."""
    s = arc_lengths(P)
    want = np.minimum(np.arange(count) * spacing, s[-1])
    return np.stack([np.interp(want, s, P[:, k]) for k in range(3)], 1)


def transport_frames(P, up=(0.0, 0.0, 1.0)):
    """Tangent (toward P[0]), normal and binormal along a polyline, by parallel transport (no twist)."""
    T_ = np.gradient(-P, axis=0)
    T_ = norm(T_)
    n0 = np.cross(T_[0], up)
    if np.linalg.norm(n0) < 1e-5:
        n0 = np.cross(T_[0], (0.0, 1.0, 0.0))
    N_ = np.zeros_like(T_)
    N_[0] = norm(n0)
    for i in range(1, len(T_)):
        n = N_[i - 1] - np.dot(N_[i - 1], T_[i]) * T_[i]
        ln = np.linalg.norm(n)
        N_[i] = n / ln if ln > 1e-9 else N_[i - 1]
    B_ = np.cross(T_, N_)
    if B_[0][2] < 0:                       # keep the head's "up" toward the sky
        N_, B_ = -N_, -B_
    return T_, N_, B_


def catmull(p0, p1, p2, p3, u, alpha=0.5):
    """Centripetal Catmull-Rom between p1 and p2 (Barry-Goldman), u in 0..1. Works on vectors."""
    def tj(ti, a, b):
        return ti + max(float(np.linalg.norm(np.atleast_1d(b - a))) ** alpha, 1e-6)
    t0 = 0.0
    t1 = tj(t0, p0, p1)
    t2 = tj(t1, p1, p2)
    t3 = tj(t2, p2, p3)
    t = t1 + (t2 - t1) * u
    a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
    a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
    a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
    b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
    b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
    return (t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2


class Track:
    """Keyframed values. keys: [(frame, value, ease)] - ease (optional) shapes the time inside the segment that
    STARTS at that key: 'lin' keeps the speed flowing through the keys (the default), 'inout' settles."""

    def __init__(self, keys, smooth=True):
        keys = sorted(keys, key=lambda k: k[0])
        self.f = np.array([k[0] for k in keys], dtype=np.float64)
        self.v = [np.atleast_1d(np.asarray(k[1], dtype=np.float64)) for k in keys]
        self.e = [k[2] if len(k) > 2 else 'lin' for k in keys]
        self.smooth = smooth and len(keys) > 2

    def __call__(self, f):
        f = float(f)
        if f <= self.f[0]:
            return self._ret(self.v[0])
        if f >= self.f[-1]:
            return self._ret(self.v[-1])
        i = int(np.searchsorted(self.f, f, side='right') - 1)
        u = (f - self.f[i]) / (self.f[i + 1] - self.f[i])
        u = EASE.get(self.e[i], EASE['lin'])(u)
        if not self.smooth:
            return self._ret(self.v[i] + (self.v[i + 1] - self.v[i]) * u)
        p1, p2 = self.v[i], self.v[i + 1]
        p0 = self.v[i - 1] if i > 0 else p1 - (p2 - p1)
        p3 = self.v[i + 2] if i + 2 < len(self.v) else p2 + (p2 - p1)
        return self._ret(catmull(p0, p1, p2, p3, u))

    @staticmethod
    def _ret(v):
        return float(v[0]) if v.size == 1 else v.copy()

    def velocity(self, f, h=0.5):
        return (np.asarray(self(f + h)) - np.asarray(self(f - h))) / (2 * h)


# ============================================================================================ numpy noise
class Perlin:
    """Improved Perlin gradient noise in 3D, vectorised; output roughly in -1..1."""
    _G = np.array([[1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0], [1, 0, 1], [-1, 0, 1], [1, 0, -1], [-1, 0, -1],
                   [0, 1, 1], [0, -1, 1], [0, 1, -1], [0, -1, -1], [1, 1, 0], [0, -1, 1], [-1, 1, 0], [0, -1, -1]],
                  dtype=np.float64)

    def __init__(self, seed=0):
        p = rng('perlin', seed).permutation(256)
        self.p = np.concatenate([p, p]).astype(np.int64)

    def __call__(self, x, y, z=0.0):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        z = np.asarray(z, dtype=np.float64) + np.zeros_like(x)
        xi, yi, zi = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64), np.floor(z).astype(np.int64)
        xf, yf, zf = x - xi, y - yi, z - zi
        xi, yi, zi = xi & 255, yi & 255, zi & 255
        u, v, w = (t * t * t * (t * (t * 6 - 15) + 10) for t in (xf, yf, zf))
        p = self.p

        def g(h, dx, dy, dz):
            gv = self._G[h & 15]
            return gv[..., 0] * dx + gv[..., 1] * dy + gv[..., 2] * dz

        a, b = p[xi] + yi, p[xi + 1] + yi
        aa, ab, ba, bb = p[a] + zi, p[a + 1] + zi, p[b] + zi, p[b + 1] + zi
        x1 = g(p[aa], xf, yf, zf) + u * (g(p[ba], xf - 1, yf, zf) - g(p[aa], xf, yf, zf))
        x2 = g(p[ab], xf, yf - 1, zf) + u * (g(p[bb], xf - 1, yf - 1, zf) - g(p[ab], xf, yf - 1, zf))
        y1 = x1 + v * (x2 - x1)
        x3 = g(p[aa + 1], xf, yf, zf - 1) + u * (g(p[ba + 1], xf - 1, yf, zf - 1) - g(p[aa + 1], xf, yf, zf - 1))
        x4 = g(p[ab + 1], xf, yf - 1, zf - 1) + u * (g(p[bb + 1], xf - 1, yf - 1, zf - 1) - g(p[ab + 1], xf, yf - 1, zf - 1))
        y2 = x3 + v * (x4 - x3)
        return y1 + w * (y2 - y1)


_PERLINS = {}


def perlin(x, y, z=0.0, seed=0):
    if seed not in _PERLINS:
        _PERLINS[seed] = Perlin(seed)
    return _PERLINS[seed](x, y, z)


def fbm(x, y, z=0.0, octaves=5, lac=2.03, gain=0.5, seed=0):
    total, amp, freq, normv = 0.0, 1.0, 1.0, 0.0
    for o in range(octaves):
        total = total + amp * perlin(np.asarray(x) * freq, np.asarray(y) * freq, np.asarray(z) * freq, seed + o)
        normv += amp
        amp *= gain
        freq *= lac
    return total / normv


def ridged(x, y, z=0.0, octaves=5, lac=2.1, gain=0.55, seed=0):
    """Ridged multifractal: sharp crests (ridges, spurs) - 0..1."""
    total, amp, freq, weight, normv = 0.0, 1.0, 1.0, 1.0, 0.0
    for o in range(octaves):
        n = 1.0 - np.abs(perlin(np.asarray(x) * freq, np.asarray(y) * freq, np.asarray(z) * freq, seed + 7 * o))
        n = n * n * weight
        weight = clamp(n * 2.0)
        total = total + n * amp
        normv += amp
        amp *= gain
        freq *= lac
    return total / normv


def worley2(x, y, seed=0):
    """Cellular noise in 2D: (F1, F2) distances to the nearest and second-nearest feature points."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xi, yi = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    f1 = np.full(x.shape, 9.0)
    f2 = np.full(x.shape, 9.0)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            cx, cy = xi + dx, yi + dy
            px = cx + hash01(cx, cy, seed, 1)
            py = cy + hash01(cx, cy, seed, 2)
            d = np.hypot(px - x, py - y)
            f2 = np.where(d < f1, f1, np.minimum(f2, d))
            f1 = np.minimum(f1, d)
    return f1, f2


def curl3(P, t=0.0, scale=0.05, seed=0, eps=0.6):
    """Divergence-free turbulence at points P (N,3) - for smoke and sparks that curl, never converge."""
    P = np.asarray(P, dtype=np.float64)
    q = P * scale

    def pot(k, X):
        return perlin(X[:, 0] + 31.4 * k, X[:, 1] - 17.2 * k, X[:, 2] + t * 0.02 + 9.1 * k, seed + k)

    e = eps * scale
    dx, dy, dz = np.array([e, 0, 0]), np.array([0, e, 0]), np.array([0, 0, e])
    d = lambda k, dv: (pot(k, q + dv) - pot(k, q - dv)) / (2 * e)
    cx = d(2, dy) - d(1, dz)
    cy = d(0, dz) - d(2, dx)
    cz = d(1, dx) - d(0, dy)
    return np.stack([cx, cy, cz], 1) * scale


# ============================================================================================ meshes
_SLOTS = []


class MeshSlot:
    """An object whose mesh is rewritten every frame. Same vertex and face counts as last time -> only the
    coordinates are written (fast, and modifiers like Subdivision keep working); anything else -> a full rebuild,
    still through foreach_set, never through slow Python loops."""

    def __init__(self, name, materials, smooth=True, shadow=True, collection=None, subdiv=0):
        self.me = bpy.data.meshes.new(name)
        self.ob = bpy.data.objects.new(name, self.me)
        (collection or bpy.context.scene.collection).objects.link(self.ob)
        for m in (materials if isinstance(materials, (list, tuple)) else [materials]):
            self.me.materials.append(m)
        self.ob.visible_shadow = shadow
        self.smooth = smooth
        self.sig = None
        if subdiv:
            mod = self.ob.modifiers.new('Subdivision', 'SUBSURF')
            mod.levels = max(0, subdiv - 1)
            mod.render_levels = subdiv
            mod.quality = 2
        _SLOTS.append(self)

    def clear(self):
        if self.sig != (0, 0):
            self.me.clear_geometry()
            self.sig = (0, 0)

    def set(self, V, F, uv=None, attrs=None, mat_idx=None, static=False):
        V = np.asarray(V, dtype=np.float32).reshape(-1, 3)
        if len(V) == 0:
            self.clear()
            return
        if isinstance(F, np.ndarray) and F.ndim == 2:
            sizes = np.full(len(F), F.shape[1], dtype=np.int64)
            loops = F.astype(np.int64).ravel()
        else:
            sizes = np.fromiter((len(f) for f in F), dtype=np.int64, count=len(F))
            loops = np.fromiter((i for f in F for i in f), dtype=np.int64, count=int(sizes.sum()))
        sig = (len(V), int(sizes.sum()))
        me = self.me
        if static and sig == self.sig:
            me.vertices.foreach_set('co', V.ravel())
            self._attrs(attrs)
            me.update()
            return
        me.clear_geometry()
        me.vertices.add(len(V))
        me.vertices.foreach_set('co', V.ravel())
        me.loops.add(len(loops))
        me.loops.foreach_set('vertex_index', loops.astype(np.int32))
        me.polygons.add(len(sizes))
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int32)
        me.polygons.foreach_set('loop_start', starts)
        try:
            me.polygons.foreach_set('loop_total', sizes.astype(np.int32))
        except Exception:
            pass
        if mat_idx is not None:
            me.polygons.foreach_set('material_index', np.asarray(mat_idx, dtype=np.int32))
        me.update(calc_edges=True)
        if self.smooth:
            try:
                me.shade_smooth()
            except Exception:
                me.polygons.foreach_set('use_smooth', np.ones(len(sizes), dtype=bool))
        if uv is not None:
            uv = np.asarray(uv, dtype=np.float32).reshape(-1, 2)
            layer = me.uv_layers.new(name='UVMap')
            layer.data.foreach_set('uv', uv[loops].ravel())
        self._attrs(attrs)
        self.sig = sig

    def _attrs(self, attrs):
        if not attrs:
            return
        me = self.me
        for name, arr in attrs.items():
            arr = np.asarray(arr, dtype=np.float32)
            a = me.attributes.get(name)
            if arr.ndim == 1:
                if a is None or a.data_type != 'FLOAT' or len(a.data) != len(arr):
                    if a is not None:
                        me.attributes.remove(a)
                    a = me.attributes.new(name, 'FLOAT', 'POINT')
                a.data.foreach_set('value', arr)
            else:
                if a is None or a.data_type != 'FLOAT_VECTOR' or len(a.data) != len(arr):
                    if a is not None:
                        me.attributes.remove(a)
                    a = me.attributes.new(name, 'FLOAT_VECTOR', 'POINT')
                a.data.foreach_set('vector', arr.ravel())


def grid_faces(rows, cols, closed=True, offset=0):
    """Quad faces for a (rows x cols) vertex grid; closed wraps the columns around (a tube)."""
    r = np.arange(rows - 1)[:, None]
    c = np.arange(cols if closed else cols - 1)[None, :]
    c2 = (c + 1) % cols if closed else c + 1
    a = r * cols + c
    b = r * cols + c2
    d = (r + 1) * cols + c2
    e = (r + 1) * cols + c
    return (np.stack([a, b, d, e], -1).reshape(-1, 4) + offset).astype(np.int64)


def loft(rings, cap_start=False, cap_end=False, u_scale=1.0):
    """rings (R, S, 3) -> verts, quad faces (list), per-vertex uv. Rings run along the body, S points around."""
    R, S, _ = rings.shape
    V = rings.reshape(-1, 3)
    F = [tuple(q) for q in grid_faces(R, S, True)]
    uu = np.repeat(np.linspace(0, 1, R) * u_scale, S)
    vv = np.tile(np.arange(S) / S, R)
    UV = [np.stack([uu, vv], 1)]
    V = [V]
    n = R * S
    if cap_start:
        V.append(rings[0].mean(0, keepdims=True))
        UV.append(np.array([[0.0, 0.5]]))
        F += [(n, (k + 1) % S, k) for k in range(S)]
        n += 1
    if cap_end:
        V.append(rings[-1].mean(0, keepdims=True))
        UV.append(np.array([[u_scale, 0.5]]))
        b = (R - 1) * S
        F += [(b + k, b + (k + 1) % S, n) for k in range(S)]
        n += 1
    return np.concatenate(V, 0), F, np.concatenate(UV, 0)


def ring_points(center, a1, a2, rx, ry, S, phase=0.0, squash=None):
    """S points of an ellipse around center in the plane (a1, a2) - vectorised over many rings at once.
    center (R,3), a1/a2 (R,3), rx/ry (R,) -> (R, S, 3)."""
    ang = phase + 2 * np.pi * np.arange(S) / S
    c, s = np.cos(ang)[None, :, None], np.sin(ang)[None, :, None]
    ry2 = ry[:, None, None] * (squash(np.sin(ang))[None, :, None] if squash else 1.0)
    return center[:, None, :] + a1[:, None, :] * c * rx[:, None, None] + a2[:, None, :] * s * ry2


def tube(points, radii, S=8):
    """A closed tube through points (P,3) with radii (P,) -> verts, faces, uv (ends capped)."""
    P = np.asarray(points, dtype=np.float64)
    Tn = norm(np.gradient(P, axis=0))
    ref = np.where(np.abs(Tn[:, 2:3]) > 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 0, 1.0]]))
    a1 = norm(np.cross(Tn, ref))
    a2 = np.cross(Tn, a1)
    rings = ring_points(P, a1, a2, np.asarray(radii, float), np.asarray(radii, float), S)
    return loft(rings, cap_start=True, cap_end=True)


def billboards(C, size, cam_right, cam_up, rot=None, aspect=1.0):
    """Camera-facing quads: C (N,3), size (N,) -> verts (4N,3), faces (N,4), uv (4N,2)."""
    C = np.asarray(C, dtype=np.float64)
    n = len(C)
    if n == 0:
        return np.zeros((0, 3)), np.zeros((0, 4), np.int64), np.zeros((0, 2))
    size = np.asarray(size, dtype=np.float64).reshape(-1)
    r = np.broadcast_to(cam_right, (n, 3))
    u = np.broadcast_to(cam_up, (n, 3))
    if rot is not None:
        c, s = np.cos(rot)[:, None], np.sin(rot)[:, None]
        r, u = r * c + u * s, u * c - r * s
    hx = r * (size * 0.5 * aspect)[:, None]
    hy = u * (size * 0.5)[:, None]
    V = np.stack([C - hx - hy, C + hx - hy, C + hx + hy, C - hx + hy], 1).reshape(-1, 3)
    F = (np.arange(n)[:, None] * 4 + np.array([0, 1, 2, 3])[None, :]).astype(np.int64)
    UV = np.tile(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64), (n, 1))
    return V, F, UV


def streaks(P0, P1, width, cam_pos):
    """Quads from P0 (tail) to P1 (head), turned to face the camera: sparks, rain of embers, motion trails."""
    P0 = np.asarray(P0, dtype=np.float64)
    P1 = np.asarray(P1, dtype=np.float64)
    n = len(P0)
    if n == 0:
        return np.zeros((0, 3)), np.zeros((0, 4), np.int64), np.zeros((0, 2))
    d = P1 - P0
    view = norm(0.5 * (P0 + P1) - cam_pos)
    side = np.cross(d, view)
    ln = np.linalg.norm(side, axis=1, keepdims=True)
    side = np.where(ln > 1e-9, side / np.maximum(ln, 1e-9), np.cross(view, [0, 0, 1.0]))
    w = (np.asarray(width, dtype=np.float64).reshape(-1) * 0.5)[:, None] * side
    V = np.stack([P0 - w, P0 + w, P1 + w, P1 - w], 1).reshape(-1, 3)
    F = (np.arange(n)[:, None] * 4 + np.array([0, 1, 2, 3])[None, :]).astype(np.int64)
    UV = np.tile(np.array([[0, 0], [0, 1], [1, 1], [1, 0]], dtype=np.float64), (n, 1))
    return V, F, UV


def chunks(C, size, seed=0):
    """Small irregular tetrahedra (lava bombs, rock debris) at C (N,3)."""
    C = np.asarray(C, dtype=np.float64)
    n = len(C)
    if n == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    k = np.arange(n)
    base = np.array([[1, 0, -0.35], [-0.5, 0.87, -0.35], [-0.5, -0.87, -0.35], [0, 0, 1.0]])
    jit = np.stack([hash01(k, seed, j) for j in range(12)], 1).reshape(n, 4, 3) * 0.6 - 0.3
    V = (C[:, None, :] + (base[None] + jit) * np.asarray(size).reshape(-1, 1, 1)).reshape(-1, 3)
    F = (k[:, None, None] * 4 + np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [2, 0, 3]])[None]).reshape(-1, 3)
    return V, F.astype(np.int64)


# ============================================================================================ shader graphs
_UNIFORMS = []


class Graph:
    """Shader node trees in a few lines: g.node(type, setting=..., Input=value_or_socket), g.math('MULTIPLY', a, b),
    g.ramp(fac, stops), g.noise(vec, ...). Inputs/outputs are found by name or identifier, enabled sockets first."""

    def __init__(self, tree, clear=True):
        self.tree = tree
        if clear:
            tree.nodes.clear()
        self.x = 0

    # -- sockets
    @staticmethod
    def _find(socks, key):
        if isinstance(key, int):
            return socks[key]
        for s in socks:
            if s.enabled and (s.name == key or s.identifier == key):
                return s
        for s in socks:
            if s.name == key or s.identifier == key:
                return s
        raise KeyError(key)

    def out(self, node, key=None):
        if key is None:
            for s in node.outputs:
                if s.enabled:
                    return s
            return node.outputs[0]
        return self._find(node.outputs, key)

    def feed(self, sock, v):
        if v is None:
            return
        if isinstance(v, bpy.types.NodeSocket):
            self.tree.links.new(v, sock)
        elif isinstance(v, bpy.types.Node):
            self.tree.links.new(self.out(v), sock)
        else:
            dv = sock.default_value
            if hasattr(dv, '__len__') and not isinstance(v, (list, tuple)):
                v = [v] * len(dv)
            if hasattr(dv, '__len__') and len(v) == 3 and len(dv) == 4:
                v = (*v, 1.0)
            sock.default_value = v

    def node(self, kind, *args, **kw):
        n = self.tree.nodes.new(kind)
        n.location = (self.x, 0)
        self.x += 180
        props = {k: v for k, v in kw.items() if not any(s.name == k or s.identifier == k for s in n.inputs)}
        for k, v in props.items():
            setattr(n, k, v)
        for i, v in enumerate(args):
            self.feed(n.inputs[i], v)
        for k, v in kw.items():
            if k not in props:
                self.feed(self._find(n.inputs, k), v)
        return n

    # -- helpers returning sockets
    def math(self, op, a, b=None, c=None, clamp=False):
        n = self.node('ShaderNodeMath', operation=op, use_clamp=clamp)
        self.feed(n.inputs[0], a)
        if b is not None:
            self.feed(n.inputs[1], b)
        if c is not None:
            self.feed(n.inputs[2], c)
        return n.outputs[0]

    def mul(self, a, b, clamp=False):
        return self.math('MULTIPLY', a, b, clamp=clamp)

    def add(self, a, b, clamp=False):
        return self.math('ADD', a, b, clamp=clamp)

    def sub(self, a, b, clamp=False):
        return self.math('SUBTRACT', a, b, clamp=clamp)

    def vmath(self, op, a, b=None, scale=None):
        n = self.node('ShaderNodeVectorMath', operation=op)
        self.feed(n.inputs[0], a)
        if b is not None:
            self.feed(n.inputs[1], b)
        if scale is not None:
            self.feed(self._find(n.inputs, 'Scale'), scale)
        return self.out(n, 'Value') if op in ('LENGTH', 'DOT_PRODUCT', 'DISTANCE') else self.out(n, 'Vector')

    def mix(self, fac, a, b, kind='RGBA', blend='MIX', clamp=False):
        n = self.node('ShaderNodeMix', data_type=kind, blend_type=blend, clamp_result=clamp)
        suffix = {'RGBA': 'Color', 'FLOAT': 'Float', 'VECTOR': 'Vector'}[kind]
        self.feed(self._find(n.inputs, 'Factor_Float'), fac)
        self.feed(self._find(n.inputs, 'A_' + suffix), a)
        self.feed(self._find(n.inputs, 'B_' + suffix), b)
        return self.out(n, 'Result_' + suffix)

    def maprange(self, v, a, b, c=0.0, d=1.0, clamp=True, interp='LINEAR'):
        n = self.node('ShaderNodeMapRange', interpolation_type=interp, clamp=clamp)
        self.feed(self._find(n.inputs, 'Value'), v)
        for key, val in (('From Min', a), ('From Max', b), ('To Min', c), ('To Max', d)):
            self.feed(self._find(n.inputs, key), val)
        return self.out(n, 'Result')

    def ramp(self, fac, stops, interp='LINEAR'):
        n = self.node('ShaderNodeValToRGB')
        cr = n.color_ramp
        cr.interpolation = interp
        el = cr.elements
        while len(el) > 1:
            el.remove(el[-1])
        el[0].position = stops[0][0]
        el[0].color = tuple(stops[0][1]) if len(stops[0][1]) == 4 else (*stops[0][1], 1.0)
        for p, c in stops[1:]:
            e = el.new(p)
            e.color = tuple(c) if len(c) == 4 else (*c, 1.0)
        self.feed(n.inputs['Fac'], fac)
        return n.outputs['Color']

    def noise(self, vec, scale=1.0, detail=4.0, rough=0.5, w=None, distortion=0.0, lac=2.0, ntype='FBM', out='Fac'):
        dims = '4D' if w is not None else '3D'
        n = self.node('ShaderNodeTexNoise', noise_dimensions=dims)
        try:
            n.noise_type = ntype
        except Exception:
            pass
        self.feed(n.inputs['Vector'], vec)
        if w is not None:
            self.feed(n.inputs['W'], w)
        for k, v in (('Scale', scale), ('Detail', detail), ('Roughness', rough), ('Distortion', distortion), ('Lacunarity', lac)):
            self.feed(self._find(n.inputs, k), v)
        return self.out(n, out)

    def voronoi(self, vec, scale=1.0, feature='F1', w=None, rand=1.0, out='Distance', metric='EUCLIDEAN'):
        dims = '4D' if w is not None else '3D'
        n = self.node('ShaderNodeTexVoronoi', voronoi_dimensions=dims, feature=feature, distance=metric)
        self.feed(n.inputs['Vector'], vec)
        if w is not None:
            self.feed(n.inputs['W'], w)
        self.feed(self._find(n.inputs, 'Scale'), scale)
        self.feed(self._find(n.inputs, 'Randomness'), rand)
        return self.out(n, out)

    def coords(self, kind='Object'):
        return self.out(self.node('ShaderNodeTexCoord'), kind)

    def attr(self, name, out='Fac'):
        n = self.node('ShaderNodeAttribute', attribute_name=name, attribute_type='GEOMETRY')
        return self.out(n, out)

    def sep(self, vec):
        n = self.node('ShaderNodeSeparateXYZ')
        self.feed(n.inputs[0], vec)
        return n.outputs['X'], n.outputs['Y'], n.outputs['Z']

    def comb(self, x=0.0, y=0.0, z=0.0):
        n = self.node('ShaderNodeCombineXYZ')
        for i, v in enumerate((x, y, z)):
            self.feed(n.inputs[i], v)
        return n.outputs[0]

    def mapping(self, vec, loc=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1)):
        n = self.node('ShaderNodeMapping')
        self.feed(n.inputs['Vector'], vec)
        self.feed(n.inputs['Location'], loc)
        self.feed(n.inputs['Rotation'], rot)
        self.feed(n.inputs['Scale'], scale)
        return n.outputs['Vector']

    def uniform(self, fn, name='u'):
        """A Value node rewritten from Python every frame: fn(frame) -> float."""
        n = self.node('ShaderNodeValue')
        n.label = name
        n.outputs[0].default_value = float(fn(1.0))
        _UNIFORMS.append((n, fn, 1))
        return n.outputs[0]

    def uniform3(self, fn, name='u3'):
        """A vector rewritten every frame: fn(frame) -> 3 floats."""
        n = self.node('ShaderNodeCombineXYZ')
        n.label = name
        _UNIFORMS.append((n, fn, 3))
        v = fn(1.0)
        for i in range(3):
            n.inputs[i].default_value = float(v[i])
        return n.outputs[0]

    def emission(self, color, strength):
        return self.out(self.node('ShaderNodeEmission', Color=color, Strength=strength))

    def additive(self, color, strength):
        """Light that adds and never occludes: emission + a fully transparent surface."""
        em = self.node('ShaderNodeEmission', Color=color, Strength=strength)
        tr = self.node('ShaderNodeBsdfTransparent')
        ad = self.node('ShaderNodeAddShader')
        self.feed(ad.inputs[0], em)
        self.feed(ad.inputs[1], tr)
        return ad.outputs[0]

    def over(self, alpha, shader):
        """shader over transparency by alpha (soft smoke, glass, fades)."""
        tr = self.node('ShaderNodeBsdfTransparent')
        mx = self.node('ShaderNodeMixShader')
        self.feed(mx.inputs[0], alpha)
        self.feed(mx.inputs[1], tr)
        self.feed(mx.inputs[2], shader)
        return mx.outputs[0]

    def surface(self, shader):
        o = self.node('ShaderNodeOutputMaterial')
        self.feed(o.inputs['Surface'], shader)
        return o

    def volume(self, shader, surface=None):
        o = self.node('ShaderNodeOutputMaterial')
        self.feed(o.inputs['Volume'], shader)
        if surface is not None:
            self.feed(o.inputs['Surface'], surface)
        return o


def material(name, blended=False, backface=True):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    if blended:
        for attr, val in (('surface_render_method', 'BLENDED'), ('blend_method', 'BLEND')):
            try:
                setattr(m, attr, val)
            except Exception:
                pass
        try:
            m.use_transparency_overlap = True
        except Exception:
            pass
    try:
        m.use_backface_culling = not backface
    except Exception:
        pass
    return m, Graph(m.node_tree)


def update_uniforms(f):
    for node, fn, k in _UNIFORMS:
        try:
            v = fn(f)
            if k == 1:
                node.outputs[0].default_value = float(v)
            else:
                for i in range(3):
                    node.inputs[i].default_value = float(v[i])
        except ReferenceError:
            pass


# ============================================================================================ objects and lights
def link(ob, coll=None):
    (coll or bpy.context.scene.collection).objects.link(ob)
    return ob


def empty(name, loc=(0, 0, 0)):
    ob = bpy.data.objects.new(name, None)
    ob.location = loc
    return link(ob)


def light(name, kind='POINT', energy=1000.0, color=(1, 1, 1), size=1.0, loc=(0, 0, 0), shadow=True):
    ld = bpy.data.lights.new(name, kind)
    ld.energy = energy
    ld.color = color
    if kind in ('POINT', 'SPOT'):
        ld.shadow_soft_size = size
    elif kind == 'SUN':
        ld.angle = size
    try:
        ld.use_shadow = shadow
    except Exception:
        pass
    ob = bpy.data.objects.new(name, ld)
    ob.location = loc
    return link(ob)


def box(name, center, dims, mat):
    """A unit cube scaled to dims: the container for a volume shader."""
    me = bpy.data.meshes.new(name)
    v = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
    me.from_pydata(v.tolist(), [], [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])
    me.update()
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    ob.location = center
    ob.scale = dims
    ob.visible_shadow = True
    return link(ob)


def reset_scene():
    """Remove everything this film builds, so a rebuild in the same Blender session starts clean."""
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.lights, bpy.data.cameras, bpy.data.curves,
                 bpy.data.node_groups, bpy.data.worlds, bpy.data.images, bpy.data.fonts):
        for b in list(coll):
            try:
                if b.users == 0 or coll in (bpy.data.materials, bpy.data.meshes):
                    coll.remove(b)
            except Exception:
                pass
    _UNIFORMS.clear()
    _SLOTS.clear()
    _REG.clear()


# ============================================================================================ the frame loop
_REG = []


class Ctx:
    """What one frame knows: the frame, the camera (set first by the director), and a shared dict."""

    def __init__(self, f):
        self.f = f
        self.t = f / FPS
        self.cam_pos = v3(0, 0, 0)
        self.cam_fwd = v3(0, 1, 0)
        self.cam_up = v3(0, 0, 1)
        self.cam_right = v3(1, 0, 0)
        self.lens = 35.0
        self.share = {}


def register(order, name, fn):
    _REG.append((order, name, fn))
    _REG.sort(key=lambda r: r[0])


LAST = {'ctx': None, 'ms': {}}


def run_frame(scene, *_):
    f = scene.frame_current + scene.frame_subframe
    ctx = Ctx(f)
    for order, name, fn in list(_REG):
        t0 = time.perf_counter()
        try:
            fn(ctx)
        except Exception:
            log_exc(f'{name} at frame {f:.2f}')
        LAST['ms'][name] = (time.perf_counter() - t0) * 1000
    update_uniforms(f)
    LAST['ctx'] = ctx


def install_handler():
    hs = bpy.app.handlers.frame_change_pre
    for h in list(hs):
        if getattr(h, '__name__', '') in ('run_frame', '_guard', 'update'):
            hs.remove(h)
    hs.append(run_frame)
