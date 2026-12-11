"""
terrain.py - the volcano, the land around it, its lava and its fire-lit ground.

The mountain is one polar mesh: rings of vertices around the summit, close together near the crater and spreading out
toward the horizon, so the detail sits where the camera looks and the far land costs almost nothing.

  height(x, y)      the whole landscape as one vectorised function: a concave stratovolcano cone, a summit crater with
                    a lip, radial erosion gullies, ridged spurs, a breach, an apron of old lava, rolling plains and a
                    ring of distant ranges for the horizon
  lava rivers       traced downhill from the rim by steepest descent, then written into the mesh as attributes:
                    lava (how much), flowU (distance along the river - the material scrolls its crust down it), flowV
                    (across the river), heat (glow spill on the rock around it)
  ground cracks     a network of glowing fissures on the plain around C, where the camera waits for the jhumka
  magma lake        the crater floor: drifting crust plates on molten rock, bright seams, bubbling
  boulders          irregular rocks scattered over flanks and plain
  lights            the crater glow and the river glows, flickering with the magma
"""
import math
import numpy as np
import bpy
from mathutils import Vector

import kit
from kit import T, END, clamp, smoothstep, lerp, bell, perlin, fbm, ridged, worley2, hash01, rng, log

# ============================================================================================ the shape of the land
PEAK = 40.0            # summit rim height
R_BASE = 96.0          # where the cone meets the plain
CRATER_R = 9.5         # crater radius at the rim
CRATER_FLOOR = 31.0    # magma lake level
FAR = 1700.0           # the mesh reaches the horizon

A = np.array([0.0, 0.0, PEAK])                 # the summit
B = np.array([-64.0, -36.0, 0.0])              # the foot of the mountain, left
C = np.array([-30.0, 122.0, 0.0])              # out on the plain, north: the sun behind the lens for the reveal


def _cone(r):
    """A stratovolcano's concave profile: steep near the top, flattening into a long apron."""
    s = clamp((r - CRATER_R) / (R_BASE - CRATER_R))
    upper = (1 - s) ** 2.1
    apron = 0.16 * np.exp(-((r - R_BASE) / 70.0) ** 2) * (r > R_BASE * 0.6)
    return PEAK * upper + PEAK * apron * (1 - upper)


def height(x, y):
    """The landscape height at (x, y) - arrays in, array out."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    r = np.hypot(x, y)
    ang = np.arctan2(y, x)
    cone = _cone(r)
    # the crater: a bowl down to the magma lake, inside a raised lip
    lip = 2.4 * np.exp(-((r - CRATER_R - 0.8) / 2.2) ** 2)
    bowl = np.where(r < CRATER_R + 0.8, PEAK - (PEAK - CRATER_FLOOR + 1.0) * (1 - (r / (CRATER_R + 0.8)) ** 2) ** 0.7, 0.0)
    # a breach in the rim toward the south-east, where most of the lava leaves
    breach = 3.2 * np.exp(-((ang - (-0.65)) / 0.22) ** 2) * np.exp(-((r - CRATER_R - 1.0) / 4.0) ** 2)
    # radial erosion gullies, warped so they never look ruled
    warp = 2.2 * fbm(x / 45.0, y / 45.0, 0.0, 3, seed=3)
    gully_band = smoothstep(CRATER_R + 2, CRATER_R + 14, r) * (1 - smoothstep(R_BASE * 0.85, R_BASE * 1.25, r))
    gullies = (np.abs(np.sin(ang * 19 + warp)) ** 0.6 - 0.62) * 3.8 * gully_band * (0.4 + r / R_BASE)
    # ridged spurs running down the flanks
    spurs = (ridged(x / 60.0, y / 60.0, 0.0, 4, seed=11) - 0.45) * 4.5 * gully_band
    jag = 1.8 * fbm(x / 6.0, y / 6.0, 0.0, 3, seed=13) * np.exp(-((r - CRATER_R - 1.0) / 3.0) ** 2)
    # fine rock detail everywhere, stronger on the cone
    detail = 2.6 * fbm(x / 16.0, y / 16.0, 0.0, 6, seed=5) * (0.35 + 0.65 * clamp(cone / PEAK + 0.2))
    grit = 0.55 * fbm(x / 4.0, y / 4.0, 0.0, 3, seed=8)
    # the plain: rolling, with old lava fields
    plain_w = smoothstep(R_BASE * 0.7, R_BASE * 1.4, r)
    plain = (5.0 * fbm(x / 120.0, y / 120.0, 0.0, 4, seed=9) + 1.8 * fbm(x / 30.0, y / 30.0, 0.0, 3, seed=19)) * plain_w
    # distant ranges ring the horizon
    ring = smoothstep(650.0, 900.0, r) * (1 - smoothstep(1450.0, 1700.0, r))
    ranges = ring * (60.0 * ridged(x / 260.0, y / 260.0, 0.0, 5, seed=23) + 30.0 * fbm(x / 400.0, y / 400.0, 0.0, 3, seed=29))
    z = np.where(r < CRATER_R + 0.8, bowl, cone) + lip + jag - breach + gullies + spurs + detail + grit + plain + ranges
    return z


def normal_at(x, y, e=0.6):
    hx = (height(x + e, y) - height(x - e, y)) / (2 * e)
    hy = (height(x, y + e) - height(x, y - e)) / (2 * e)
    n = np.stack([-hx, -hy, np.ones_like(hx)], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def surface(p, clearance=0.0):
    """The point on the ground under p, lifted by clearance."""
    p = np.asarray(p, dtype=np.float64)
    return np.array([p[0], p[1], float(height(p[0], p[1])) + clearance])


# ============================================================================================ lava rivers
RIVER_STARTS = [-0.65, -0.35, -1.05, 0.55, 2.4, 3.6]       # angles on the rim where lava spills


def trace_river(a0, seed):
    """Steepest descent from the rim with momentum and a little wander - the path lava would take."""
    r0 = CRATER_R + 1.5
    p = np.array([r0 * math.cos(a0), r0 * math.sin(a0)])
    pts = [p.copy()]
    vel = np.array([math.cos(a0), math.sin(a0)]) * 0.5
    g = rng('river', seed)
    for i in range(900):
        e = 0.7
        hx = (height(p[0] + e, p[1]) - height(p[0] - e, p[1])) / (2 * e)
        hy = (height(p[0], p[1] + e) - height(p[0], p[1] - e)) / (2 * e)
        grad = np.array([float(hx), float(hy)])
        slope = np.linalg.norm(grad)
        down = -grad / (slope + 1e-9)
        wander = g.normal(0, 0.12, 2)
        vel = vel * 0.78 + (down + wander) * 0.22
        vel = vel / (np.linalg.norm(vel) + 1e-9)
        step = 0.9 + 0.6 * min(1.0, slope)
        p = p + vel * step
        pts.append(p.copy())
        rr = np.hypot(*p)
        if rr > R_BASE * (1.25 + 0.25 * g.random()) or (slope < 0.02 and rr > R_BASE * 0.8):
            break
    P = np.array(pts)
    z = height(P[:, 0], P[:, 1])
    return np.column_stack([P, z])


def river_fields(X, Y, rivers):
    """For every vertex: lava amount, distance along its river (flowU), signed distance across (flowV), heat."""
    n = X.size
    lava = np.zeros(n)
    flow_u = np.zeros(n)
    flow_v = np.zeros(n)
    heat = np.zeros(n)
    best = np.full(n, 1e9)
    x = X.ravel()
    y = Y.ravel()
    for ri, P in enumerate(rivers):
        s = kit.arc_lengths(P)
        total = s[-1]
        lo, hi = P[:, :2].min(0) - 14, P[:, :2].max(0) + 14
        idx = np.nonzero((x > lo[0]) & (x < hi[0]) & (y > lo[1]) & (y < hi[1]))[0]
        if len(idx) == 0:
            continue
        q = np.stack([x[idx], y[idx]], 1)
        dmin = np.full(len(idx), 1e9)
        umin = np.zeros(len(idx))
        vmin = np.zeros(len(idx))
        for j in range(len(P) - 1):
            a, b = P[j, :2], P[j + 1, :2]
            ab = b - a
            L2 = float(np.dot(ab, ab)) + 1e-9
            t = clamp(((q - a) @ ab) / L2)
            proj = a + t[:, None] * ab
            dv = q - proj
            d = np.linalg.norm(dv, axis=1)
            closer = d < dmin
            dmin = np.where(closer, d, dmin)
            umin = np.where(closer, s[j] + t * math.sqrt(L2), umin)
            side = np.sign(ab[0] * dv[:, 1] - ab[1] * dv[:, 0])
            vmin = np.where(closer, d * side, vmin)
        uu = umin / total
        width = 0.9 + 2.6 * uu + 0.8 * hash01(ri, 3)
        width *= 1 + 0.35 * np.sin(umin * 0.21 + ri)
        m = smoothstep(width, width * 0.35, dmin) * smoothstep(0.0, 0.04, uu) * (1 - smoothstep(0.92, 1.0, uu) * 0.6)
        take = dmin < best[idx]
        best[idx] = np.where(take, dmin, best[idx])
        lava[idx] = np.maximum(lava[idx], m)
        flow_u[idx] = np.where(take, umin, flow_u[idx])
        flow_v[idx] = np.where(take, vmin / np.maximum(width, 0.5), flow_v[idx])
        heat[idx] = np.maximum(heat[idx], np.exp(-np.maximum(dmin - width * 0.5, 0) / 3.5) * (1 - 0.5 * uu))
    return lava, flow_u, flow_v, heat


# ============================================================================================ the mesh
def polar_grid(n_r=360, n_a=720):
    """Rings around the summit: dense near the crater, sparse at the horizon."""
    s = np.linspace(0.0, 1.0, n_r)
    r = 0.15 + FAR * (np.exp(5.2 * s) - 1) / (math.exp(5.2) - 1)
    a = np.linspace(0, 2 * np.pi, n_a, endpoint=False)
    R, Aa = np.meshgrid(r, a, indexing='ij')
    X, Y = R * np.cos(Aa), R * np.sin(Aa)
    return X, Y, n_r, n_a


def build_land(mat):
    X, Y, n_r, n_a = polar_grid()
    Z = height(X, Y)
    V = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    F = kit.grid_faces(n_r, n_a, closed=True)
    centre = len(V)
    V = np.vstack([V, [[0.0, 0.0, float(height(0.0, 0.0))]]])
    fan = np.stack([np.full(n_a, centre), (np.arange(n_a) + 1) % n_a, np.arange(n_a)], 1)
    faces = [tuple(q) for q in F] + [tuple(t) for t in fan]
    rivers = [trace_river(a, i) for i, a in enumerate(RIVER_STARTS)]
    lava, fu, fv, heat = river_fields(X, Y, rivers)
    r = np.hypot(X, Y).ravel()
    rim = np.exp(-((r - CRATER_R - 1.0) / 3.0) ** 2)
    # ash settles on the gentle slopes; sulphur stains the rim
    n = normal_at(X.ravel(), Y.ravel())
    ash = clamp((n[:, 2] - 0.82) * 5.0) * (1 - clamp(heat.ravel() * 1.5))
    # glowing fissures around C and along the foot of the mountain
    dC = np.hypot(X.ravel() - C[0], Y.ravel() - C[1])
    crack = np.exp(-(np.maximum(dC - 6.0, 0) / 30.0) ** 2)
    crack *= clamp(fbm(X.ravel() / 22.0, Y.ravel() / 22.0, 0.0, 3, seed=41) * 2.5 + 0.2)
    attrs = dict(lava=np.append(lava, 0.0), flowU=np.append(fu, 0.0), flowV=np.append(fv, 0.0),
                 heat=np.append(heat, 1.0), rim=np.append(rim, 1.0), ash=np.append(ash, 0.0),
                 crack=np.append(crack, 0.0), dist=np.append(r, 0.0))
    slot = kit.MeshSlot('Land', [mat], smooth=True, shadow=True)
    slot.set(V, faces, attrs=attrs)
    log(f'terrain: {len(V)} vertices, {len(rivers)} lava rivers')
    return slot, rivers


# ============================================================================================ materials
def rock_material():
    m, g = kit.material('Rock')
    co = g.coords('Object')
    t = g.uniform(lambda f: f / kit.FPS, 'time')
    # --- the rock itself: basalt, rust, ash, sulphur
    big = g.noise(co, scale=0.018, detail=6, rough=0.55)
    mid = g.noise(co, scale=0.11, detail=8, rough=0.6)
    cells = g.voronoi(co, scale=0.45, feature='F1', out='Distance')
    base = g.ramp(big, [(0.30, (0.016, 0.014, 0.013)), (0.50, (0.045, 0.036, 0.032)), (0.70, (0.085, 0.06, 0.048))])
    rust = g.ramp(mid, [(0.45, (0.0, 0.0, 0.0)), (0.62, (0.16, 0.055, 0.025))])
    col = g.mix(0.6, base, rust, blend='ADD')
    ash = g.attr('ash')
    col = g.mix(g.mul(ash, 0.75), col, (0.13, 0.12, 0.115))
    rim = g.attr('rim')
    sulphur = g.mul(rim, g.maprange(mid, 0.5, 0.7, 0.0, 0.8))
    col = g.mix(sulphur, col, (0.42, 0.36, 0.08))
    heat = g.attr('heat')
    scorch = g.maprange(heat, 0.2, 0.9, 0.0, 1.0)
    col = g.mix(g.mul(scorch, 0.7), col, (0.02, 0.012, 0.01))
    # --- relief: three scales of bump
    h1 = g.add(g.mul(mid, 0.6), g.mul(cells, 0.5))
    fine = g.noise(co, scale=1.8, detail=4, rough=0.7)
    h2 = g.add(h1, g.mul(fine, 0.25))
    bump = g.node('ShaderNodeBump', Strength=0.55, Distance=0.5, Height=h2)
    # --- lava: a crust of dark plates drifting down the river, molten seams between them
    lava = g.attr('lava')
    fu = g.attr('flowU')
    fv = g.attr('flowV')
    flow = g.comb(g.sub(g.mul(fu, 0.45), g.mul(t, 0.6)), g.mul(fv, 1.2), g.mul(t, 0.03))
    plates = g.voronoi(flow, scale=1.0, feature='DISTANCE_TO_EDGE', out='Distance')
    churn = g.noise(flow, scale=2.2, detail=5, rough=0.6, w=g.mul(t, 0.4))
    seam = g.maprange(plates, 0.0, 0.08, 1.0, 0.0)
    molten = g.add(g.mul(seam, 0.75), g.mul(g.maprange(churn, 0.45, 0.75, 0.0, 1.0), 0.45))
    core = g.maprange(g.math('ABSOLUTE', fv), 0.0, 0.55, 1.0, 0.25)
    temp = g.mul(g.mul(molten, core), lava)
    cool = g.maprange(fu, 0.0, 90.0, 1.0, 0.55)
    temp = g.mul(temp, cool)
    lava_col = g.ramp(temp, [(0.0, (0.0, 0.0, 0.0)), (0.12, (0.35, 0.02, 0.0)), (0.35, (1.0, 0.16, 0.01)),
                             (0.6, (1.0, 0.45, 0.04)), (0.85, (1.0, 0.82, 0.35)), (1.0, (1.0, 0.95, 0.75))])
    # --- ground fissures: thin glowing lines in the plain, breathing slowly
    crack = g.attr('crack')
    cv = g.voronoi(co, scale=0.07, feature='DISTANCE_TO_EDGE', out='Distance')
    cv2 = g.voronoi(g.mapping(co, scale=(1.7, 1.7, 1.7)), scale=0.07, feature='DISTANCE_TO_EDGE', out='Distance')
    fis = g.math('MAXIMUM', g.maprange(cv, 0.0, 0.035, 1.0, 0.0), g.mul(g.maprange(cv2, 0.0, 0.03, 1.0, 0.0), 0.6))
    breathe = g.noise(co, scale=0.03, detail=2, w=g.mul(t, 0.25))
    fis = g.maprange(g.mul(g.mul(fis, crack), g.maprange(breathe, 0.35, 0.7, 0.4, 1.0)), 0.3, 0.8, 0.0, 1.0)
    fis_col = g.ramp(fis, [(0.0, (0, 0, 0)), (0.3, (0.6, 0.05, 0.0)), (0.7, (1.0, 0.32, 0.02)), (1.0, (1.0, 0.7, 0.25))])
    emis = g.mix(0.5, lava_col, fis_col, blend='ADD')
    # the lava's own surface is smooth and dark where it has cooled
    rough = g.mix(lava, 0.93, 0.55, kind='FLOAT')
    bs = g.node('ShaderNodeBsdfPrincipled', **{'Base Color': g.mix(lava, col, (0.012, 0.009, 0.008)),
                                               'Roughness': rough, 'Normal': g.out(bump, 'Normal'),
                                               'Emission Color': emis, 'Emission Strength': 6.5})
    try:
        bs.inputs['Specular IOR Level'].default_value = 0.35
    except Exception:
        pass
    g.surface(bs)
    return m


def magma_material():
    m, g = kit.material('Magma')
    co = g.coords('Object')
    t = g.uniform(lambda f: f / kit.FPS, 'time')
    drift = g.comb(g.mul(t, 0.06), g.mul(t, -0.04), 0.0)
    p = g.vmath('ADD', co, drift)
    plates = g.voronoi(p, scale=0.55, feature='DISTANCE_TO_EDGE', w=g.mul(t, 0.03), out='Distance')
    boil = g.noise(p, scale=0.9, detail=7, rough=0.65, w=g.mul(t, 0.5))
    bubbles = g.voronoi(p, scale=1.6, feature='F1', w=g.mul(t, 0.8), out='Distance')
    pop = g.maprange(bubbles, 0.0, 0.18, 1.0, 0.0)
    seam = g.maprange(plates, 0.0, 0.16, 1.0, 0.0)
    surge = g.uniform(lambda f: (1.0 + 1.6 * float(bell(f, T['erupt'] - 6, 30)) + 0.8 * float(bell(f, T['rise'], 40)))
                      * (1 - 0.6 * float(bell(f, (T['rim'] + 814) / 2, 22))), 'surge')
    temp = g.mul(g.add(g.add(g.mul(seam, 0.8), g.mul(boil, 0.5)), g.mul(pop, 0.5)), surge)
    col = g.ramp(g.mul(temp, 0.6), [(0.0, (0.05, 0.005, 0.0)), (0.25, (0.6, 0.04, 0.0)), (0.5, (1.0, 0.28, 0.02)),
                                    (0.75, (1.0, 0.62, 0.12)), (1.0, (1.0, 0.93, 0.7))])
    bs = g.node('ShaderNodeBsdfPrincipled', **{'Base Color': (0.02, 0.01, 0.008), 'Roughness': 0.6,
                                               'Emission Color': col, 'Emission Strength': 4.5})
    g.surface(bs)
    return m


def boulder_material():
    m, g = kit.material('Boulder')
    co = g.coords('Object')
    n = g.noise(co, scale=1.2, detail=8, rough=0.6)
    col = g.ramp(n, [(0.3, (0.02, 0.018, 0.017)), (0.7, (0.08, 0.06, 0.05))])
    bump = g.node('ShaderNodeBump', Strength=0.8, Distance=0.3, Height=n)
    bs = g.node('ShaderNodeBsdfPrincipled', **{'Base Color': col, 'Roughness': 0.88, 'Normal': g.out(bump, 'Normal')})
    g.surface(bs)
    return m


# ============================================================================================ magma lake, boulders
def build_magma(mat):
    rings, seg = 24, 96
    r = np.linspace(0.0, CRATER_R + 1.5, rings)
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    R, Aa = np.meshgrid(r, a, indexing='ij')
    X, Y = R * np.cos(Aa), R * np.sin(Aa)
    Z = CRATER_FLOOR + 0.25 * fbm(X / 3.0, Y / 3.0, 0.0, 3, seed=51)
    V = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    F = kit.grid_faces(rings, seg, closed=True)
    slot = kit.MeshSlot('MagmaLake', [mat], smooth=True, shadow=False)
    slot.set(V, F)
    return slot


def build_boulders(mat, count=520):
    g = rng('boulders')
    ang = g.uniform(0, 2 * np.pi, count)
    rad = R_BASE * (0.25 + 1.6 * g.random(count) ** 1.4)
    x, y = rad * np.cos(ang), rad * np.sin(ang)
    z = height(x, y)
    size = 0.4 + 2.6 * g.random(count) ** 3
    verts, faces = [], []
    base_v, base_f = _ico()
    for i in range(count):
        jitter = 1 + 0.35 * g.normal(0, 1, (len(base_v), 1))
        squash = np.array([1.0, 0.8 + 0.4 * g.random(), 0.55 + 0.35 * g.random()])
        v = base_v * jitter * squash * size[i]
        th = g.uniform(0, 2 * np.pi)
        rot = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]])
        v = v @ rot.T + np.array([x[i], y[i], z[i] - size[i] * 0.25])
        verts.append(v)
        faces.append(base_f + i * len(base_v))
    slot = kit.MeshSlot('Boulders', [mat], smooth=False, shadow=True)
    slot.set(np.vstack(verts), np.vstack(faces))
    return slot


def _ico():
    t = (1 + 5 ** 0.5) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], dtype=np.float64)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2],
                  [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11],
                  [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    return v, f


# ============================================================================================ lights
class Lights:
    def __init__(self, rivers):
        self.crater = kit.light('CraterGlow', 'POINT', 0, (1.0, 0.36, 0.08), 7.0, (0, 0, CRATER_FLOOR + 6))
        self.crater_low = kit.light('CraterUnder', 'POINT', 0, (1.0, 0.25, 0.04), 4.0, (0, 0, CRATER_FLOOR + 1), shadow=False)
        self.river = []
        for i, P in enumerate(rivers[:4]):
            k = min(len(P) - 1, max(3, len(P) // 4))
            p = P[k] + np.array([0, 0, 2.5])
            self.river.append(kit.light(f'RiverGlow{i}', 'POINT', 0, (1.0, 0.3, 0.05), 3.0, tuple(p), shadow=False))
        self.cracks = kit.light('CrackGlow', 'POINT', 0, (1.0, 0.33, 0.06), 9.0, (C[0] * 0.8, C[1] * 0.8, 3.0), shadow=False)

    def update(self, ctx):
        f = ctx.f
        fl = kit.flicker(f, 1, 0.8)
        # the closer the lens, the less light the crater may throw at it (or the rim burns out)
        near = float(clamp((np.linalg.norm(ctx.cam_pos - np.array([0, 0, CRATER_FLOOR])) / 70.0) ** 2, 0.08, 1.0))
        surge = (1 + 2.5 * float(bell(f, T['erupt'] - 4, 26)) + 1.2 * float(bell(f, T['rise'] + 10, 40))) * (1 - 0.55 * float(smoothstep(T['rise'] + 20, T['title'], f)))
        rumble = float(smoothstep(T['push'], T['erupt'], f))
        self.crater.data.energy = 3.5e4 * (0.75 + 0.5 * fl) * surge * (1 + 0.6 * rumble) * near
        self.crater_low.data.energy = 1.2e4 * (0.8 + 0.4 * kit.flicker(f, 7, 1.3)) * surge * near
        for i, L in enumerate(self.river):
            L.data.energy = 2.5e3 * (0.8 + 0.4 * kit.flicker(f, 11 + i, 0.6))
        act4 = float(smoothstep(T['base'] - 30, T['base'], f)) * (1 - 0.5 * float(smoothstep(T['back'], T['rise'], f)))
        self.cracks.data.energy = 9.0e3 * (0.7 + 0.5 * kit.flicker(f, 23, 0.5)) * (0.3 + 0.7 * act4)


# ============================================================================================ heat haze above the crater
def heat_haze_material():
    """A faint, rising, refractive-looking shimmer: emissive wisps over the crater (cheap stand-in for refraction)."""
    m, g = kit.material('HeatHaze', blended=True)
    co = g.coords('Object')
    t = g.uniform(lambda f: f / kit.FPS, 'time')
    rise = g.vmath('ADD', co, g.comb(0.0, 0.0, g.mul(t, -0.6)))
    n = g.noise(rise, scale=0.35, detail=4, rough=0.55, distortion=1.5)
    x, y, z = g.sep(co)
    fade = g.mul(g.maprange(z, 0.0, 0.2, 0.0, 1.0), g.maprange(z, 0.5, 1.0, 1.0, 0.0))
    a = g.mul(g.maprange(n, 0.5, 0.75, 0.0, 0.08), fade)
    g.surface(g.over(a, g.emission((1.0, 0.45, 0.15), 1.5)))
    return m


def build_haze(mat):
    """Vertical sheets in a star over the crater, each facing a different way: shimmer from every angle."""
    V, F, UV = [], [], []
    for k in range(6):
        a = k * math.pi / 6
        d = np.array([math.cos(a), math.sin(a), 0.0]) * (CRATER_R + 2)
        base = len(V)
        for zz in (CRATER_FLOOR, CRATER_FLOOR + 30):
            V += [(-d[0], -d[1], zz), (d[0], d[1], zz)]
        F.append((base, base + 1, base + 3, base + 2))
    slot = kit.MeshSlot('HeatHaze', [mat], smooth=False, shadow=False)
    slot.set(np.array(V), F)
    return slot


# ============================================================================================ fumaroles (steam vents)
# Points on the flanks where steam leaks out of the rock: thin rising volumes that catch the sun and the lava light.
VENTS = [(-0.2, 0.36), (1.1, 0.42), (2.0, 0.3), (2.9, 0.55), (4.2, 0.48), (5.3, 0.33), (-1.4, 0.62)]


def vent_positions():
    out = []
    for a, frac in VENTS:
        r = CRATER_R + 4 + frac * (R_BASE - CRATER_R)
        x, y = r * math.cos(a), r * math.sin(a)
        out.append(np.array([x, y, float(height(x, y))]))
    return out


def steam_material(k):
    m, g = kit.material(f'Steam{k}')
    co = g.coords('Object')
    t = g.uniform(lambda f: f / kit.FPS, 'time')
    x, y, z = g.sep(co)
    up = g.vmath('ADD', co, g.comb(g.mul(t, 0.05), 0.0, g.mul(t, -0.22)))
    n = g.noise(up, scale=3.2, detail=7, rough=0.6, distortion=0.8, w=g.add(g.mul(t, 0.15), float(k)))
    radial = g.vmath('LENGTH', g.comb(x, y, 0.0))
    width = g.maprange(z, -0.5, 0.5, 0.08, 0.42)
    inside = g.maprange(g.math('DIVIDE', radial, width), 1.0, 0.3, 0.0, 1.0)
    top = g.maprange(z, 0.2, 0.5, 1.0, 0.0)
    dens = g.mul(g.mul(g.maprange(n, 0.42, 0.68, 0.0, 1.0), inside), top)
    vol = g.node('ShaderNodeVolumePrincipled', Color=(0.85, 0.82, 0.8), Density=g.mul(dens, 0.35), Anisotropy=0.45)
    g.volume(vol)
    return m


def build_vents():
    boxes = []
    for k, p in enumerate(vent_positions()):
        hgt = 14 + 6 * hash01(k, 61)
        boxes.append(kit.box(f'Vent{k}', (p[0], p[1], p[2] + hgt * 0.5 - 0.5), (9, 9, hgt), steam_material(k)))
    return boxes


# ============================================================================================ spatter cones on a fissure
# A line of small cones on the south flank, each with a glowing throat: a flank fissure feeding the rivers.
FISSURE = [(0.05, 0.42), (0.14, 0.47), (0.22, 0.53), (0.31, 0.58)]


def spatter_cones(mat_rock, mat_glow):
    V, Fc, Vg, Fg = [], [], [], []
    seg = 28
    for k, (a, frac) in enumerate(FISSURE):
        r = CRATER_R + 4 + frac * (R_BASE - CRATER_R)
        cx, cy = r * math.cos(a), r * math.sin(a)
        cz = float(height(cx, cy))
        h = 2.8 + 1.4 * hash01(k, 71)
        rad = 4.0 + 1.5 * hash01(k, 72)
        rings = []
        for j, s in enumerate(np.linspace(0, 1, 7)):
            rr = rad * (1 - 0.78 * s) + 0.35 * np.sin(np.arange(seg) * 1.7 + k) * (1 - s)
            zz = cz + h * (s ** 0.8) - 0.4
            ang = np.linspace(0, 2 * np.pi, seg, endpoint=False)
            rings.append(np.stack([cx + rr * np.cos(ang), cy + rr * np.sin(ang), np.full(seg, zz)], 1))
        rings = np.array(rings)
        v, f, _ = kit.loft(rings)
        base = sum(len(x) for x in V)
        V.append(v)
        Fc += [tuple(i + base for i in q) for q in f]
        # the glowing throat: a small disc inside the top ring
        top = rings[-1]
        cen = top.mean(0) - np.array([0, 0, 0.35])
        gb = sum(len(x) for x in Vg)
        Vg.append(np.vstack([cen[None], top * 0.92 + cen * 0.08]))
        Fg += [(gb, gb + 1 + i, gb + 1 + (i + 1) % seg) for i in range(seg)]
    cones = kit.MeshSlot('SpatterCones', [mat_rock], smooth=True, shadow=True)
    cones.set(np.vstack(V), Fc)
    throats = kit.MeshSlot('SpatterThroats', [mat_glow], smooth=True, shadow=False)
    throats.set(np.vstack(Vg), Fg)
    return cones, throats


# ============================================================================================ lava pools where rivers end
def build_pools(mat, rivers):
    """Where each river reaches the plain it spreads into a pool of crusting lava."""
    V, F, A_lava, A_u, A_v = [], [], [], [], []
    seg, rings = 40, 8
    for i, P in enumerate(rivers):
        end = P[-1]
        rad = 6 + 7 * hash01(i, 81)
        ang = np.linspace(0, 2 * np.pi, seg, endpoint=False)
        wob = 1 + 0.25 * np.sin(ang * 3 + i) + 0.12 * np.sin(ang * 7 + 2 * i)
        base = sum(len(x) for x in V)
        pts = []
        for j, s in enumerate(np.linspace(0.0, 1.0, rings)):
            rr = rad * s * wob
            xx, yy = end[0] + rr * np.cos(ang), end[1] + rr * np.sin(ang)
            zz = height(xx, yy) + 0.35 * (1 - s) + 0.1
            pts.append(np.stack([xx, yy, zz], 1))
        pts = np.array(pts).reshape(-1, 3)
        V.append(pts)
        F += [tuple(q + base) for q in kit.grid_faces(rings, seg, True)]
        s_all = np.repeat(np.linspace(0, 1, rings), seg)
        A_lava.append(smoothstep(1.0, 0.55, s_all))
        A_u.append(np.full(len(pts), 120.0) + s_all * 10)
        A_v.append(np.tile(np.cos(ang), rings) * s_all)
    slot = kit.MeshSlot('LavaPools', [mat], smooth=True, shadow=False)
    slot.set(np.vstack(V), F, attrs=dict(lava=np.concatenate(A_lava), flowU=np.concatenate(A_u),
                                         flowV=np.concatenate(A_v), heat=np.concatenate(A_lava),
                                         rim=np.zeros(sum(len(x) for x in V)), ash=np.zeros(sum(len(x) for x in V)),
                                         crack=np.zeros(sum(len(x) for x in V))))
    return slot


def throat_material():
    m, g = kit.material('Throat')
    t = g.uniform(lambda f: f / kit.FPS, 'time')
    n = g.noise(g.coords('Object'), scale=1.4, detail=5, w=g.mul(t, 0.7))
    col = g.ramp(n, [(0.3, (0.8, 0.12, 0.0)), (0.6, (1.0, 0.5, 0.05)), (0.8, (1.0, 0.85, 0.45))])
    g.surface(g.emission(col, 14.0))
    return m


# ============================================================================================ charred trees: a sense of scale
def build_trees(count=46):
    """Dead, burnt trees on the plain near C and along the base: tiny against the mountain, they give it size."""
    g = rng('trees')
    m, gr = kit.material('Charred')
    n = gr.noise(gr.coords('Object'), scale=6.0, detail=4)
    ember = gr.maprange(gr.noise(gr.coords('Object'), scale=2.0, detail=2), 0.62, 0.75, 0.0, 1.0)
    bs = gr.node('ShaderNodeBsdfPrincipled', **{'Base Color': gr.ramp(n, [(0.3, (0.01, 0.009, 0.008)), (0.7, (0.04, 0.03, 0.025))]),
                                                'Roughness': 0.95, 'Emission Color': (1.0, 0.25, 0.03),
                                                'Emission Strength': gr.mul(ember, 3.0)})
    gr.surface(bs)
    V, F = [], []
    for i in range(count):
        if i < count * 0.6:
            ang = g.uniform(-0.9, 0.3)
            rr = g.uniform(R_BASE * 0.95, R_BASE * 1.6)
            x, y = C[0] + g.normal(0, 22), C[1] + g.normal(0, 22)
            x, y = (x, y) if i % 2 else (rr * math.cos(ang), rr * math.sin(ang))
        else:
            ang = g.uniform(0, 2 * np.pi)
            rr = g.uniform(R_BASE * 1.1, R_BASE * 2.2)
            x, y = rr * math.cos(ang), rr * math.sin(ang)
        z = float(height(x, y)) - 0.3
        hgt = g.uniform(2.2, 4.6)
        lean = g.normal(0, 0.12, 2)
        trunk = np.array([[x + lean[0] * hgt * s * s, y + lean[1] * hgt * s * s, z + hgt * s] for s in np.linspace(0, 1, 6)])
        v, f, _ = kit.tube(trunk, np.linspace(0.16, 0.03, 6), S=6)
        branches = [(v, f)]
        for b in range(g.integers(2, 5)):
            s0 = g.uniform(0.45, 0.85)
            p0 = trunk[0] + (trunk[-1] - trunk[0]) * s0
            d = np.array([g.normal(), g.normal(), 0.9 + g.random()])
            d /= np.linalg.norm(d)
            ln = g.uniform(0.6, 1.6)
            pts = np.array([p0 + d * ln * s + np.array([0, 0, -0.2 * s * s]) for s in np.linspace(0, 1, 4)])
            branches.append(kit.tube(pts, np.linspace(0.06, 0.015, 4), S=5)[:2])
        for v, f in branches:
            base = sum(len(a) for a in V)
            V.append(v)
            F += [tuple(i + base for i in q) for q in f]
    slot = kit.MeshSlot('DeadTrees', [m], smooth=True, shadow=True)
    slot.set(np.vstack(V), F)
    return slot


# ============================================================================================ the mountain's mood, for others
def rumble(f):
    """How hard the ground shakes (0..1+): a growing tremor before the eruption, the blast, aftershocks, and a
    deep heave when the jhumka is born. The director turns this into camera shake; the score into sub-bass."""
    build = 0.35 * float(smoothstep(T['push'] - 20, T['erupt'], f)) ** 2
    blast = 1.0 * float(bell(f, T['erupt'] + 3, 9)) + 0.45 * float(bell(f, T['erupt'] + 24, 16))
    after = 0.12 * float(bell(f, T['circle'] + 10, 30))
    birth = 0.3 * float(bell(f, T['rise'] + 4, 14))
    return build + blast + after + birth


# ============================================================================================ build + per-frame update
class Terrain:
    def __init__(self):
        self.rock = rock_material()
        self.land, self.rivers = build_land(self.rock)
        self.magma = build_magma(magma_material())
        self.boulders = build_boulders(boulder_material())
        self.haze = build_haze(heat_haze_material())
        self.vents = build_vents()
        self.cones, self.throats = spatter_cones(self.rock, throat_material())
        self.pools = build_pools(self.rock, self.rivers)
        self.trees = build_trees()
        self.lights = Lights(self.rivers)
        log('terrain: vents, spatter cones, pools and trees placed')

    def update(self, ctx):
        self.lights.update(ctx)
        # the magma lake heaves before the eruption and as the jhumka is born from it
        lift = 0.8 * float(bell(ctx.f, T['erupt'] - 8, 20)) + 0.5 * float(bell(ctx.f, T['rise'], 30))
        self.magma.ob.location.z = lift + 0.15 * math.sin(ctx.f * 0.11)
        # vents puff harder when the mountain is restless
        restless = float(smoothstep(T['push'], T['erupt'], ctx.f)) * (1 - float(smoothstep(T['sky'], T['base'], ctx.f)))
        for k, b in enumerate(self.vents):
            b.scale.z = (14 + 6 * float(hash01(k, 61))) * (1 + 0.5 * restless)


def build():
    tr = Terrain()
    kit.register(20, 'terrain', tr.update)
    return tr
