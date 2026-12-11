# A cinematic volcano film, built inside Blender 5.3 (EEVEE).
# One continuous camera: down through red-white clouds -> the volcano below -> sideways -> a fire dragon bursts out of
# the crater, circles it, sweeps past the lens -> up to the sun -> back down to the base (C), up the flank to the
# summit (A), a look into the mouth -> back at C: a molten jhumka rises from the crater -> "These earrings are as hot
# as you." The dragon, its embers and its breath are rebuilt every frame from one path (a pure function of the frame).
import bpy, bmesh, math, os
import numpy as np
from mathutils import Vector, Matrix, Euler

FPS = 24
END = 912                      # 38 s
W, H = 1080, 1920
ROOT = os.environ.get('FILM_ROOT') or os.path.dirname(os.path.abspath(__file__))
FONT = os.path.join(ROOT, 'assets', 'f1.ttf')
RNG = np.random.default_rng(7)

# ------------------------------------------------------------------------------------------------- reset
for o in list(bpy.data.objects): bpy.data.objects.remove(o, do_unlink=True)
for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.lights, bpy.data.cameras, bpy.data.curves, bpy.data.node_groups):
    for b in list(coll):
        try: coll.remove(b)
        except Exception: pass
sc = bpy.context.scene
sc.frame_start, sc.frame_end = 1, END
sc.render.fps = FPS

def link(o):
    sc.collection.objects.link(o); return o

# ------------------------------------------------------------------------------------------------- noise helpers
def vnoise(x, y, seed=0):
    xi, yi = np.floor(x).astype(int), np.floor(y).astype(int)
    xf, yf = x - xi, y - yi
    def h(a, b):
        n = (a * 374761393 + b * 668265263 + seed * 1442695041) & 0xffffffff
        n = (n ^ (n >> 13)) * 1274126177 & 0xffffffff
        return (n & 0xffff) / 65535.0
    u, v = xf * xf * (3 - 2 * xf), yf * yf * (3 - 2 * yf)
    a, b, c, d = h(xi, yi), h(xi + 1, yi), h(xi, yi + 1), h(xi + 1, yi + 1)
    return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v

def fbm(x, y, oct=5, seed=0):
    s, amp, f = 0, 1, 1
    for i in range(oct):
        s += amp * (vnoise(x * f, y * f, seed + i) - 0.5); amp *= 0.5; f *= 2.03
    return s

# ------------------------------------------------------------------------------------------------- node helpers
def mat(name):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    return m, nt

def N(nt, kind, **kw):
    n = nt.nodes.new(kind)
    for k, v in kw.items():
        if k in n.inputs: n.inputs[k].default_value = v
        else: setattr(n, k, v)
    return n

def L(nt, a, b): nt.links.new(a, b)

def ramp(nt, stops):
    r = N(nt, 'ShaderNodeValToRGB'); el = r.color_ramp.elements
    while len(el) > 2: el.remove(el[-1])
    el[0].position, el[0].color = stops[0]
    el[1].position, el[1].color = stops[-1]
    for p, c in stops[1:-1]:
        e = el.new(p); e.color = c
    return r

def anim_w(node, k=0.02):
    # W of a 4D noise drifts with the frame: a driver keeps it a pure function of the frame
    d = node.inputs['W'].driver_add('default_value').driver
    d.expression = f'frame*{k}'

# ------------------------------------------------------------------------------------------------- the volcano
A = Vector((0, 0, 40))          # summit
B = Vector((-62, -38, 1.5))     # base, left
C = Vector((58, -44, 1.5))      # base, right: the camera's station
CR = 9.0                        # crater radius

def build_volcano():
    n, size = 340, 640.0
    xs = np.linspace(-size / 2, size / 2, n)
    X, Y = np.meshgrid(xs, xs)
    R = np.hypot(X, Y); ang = np.arctan2(Y, X)
    cone = 40 * np.clip(1 - (R - CR) / 92, 0, 1) ** 1.35
    rim = 2.2 * np.exp(-((R - CR - 1.0) / 2.6) ** 2)
    crater = np.where(R < CR + 0.6, -10 * (1 - (R / (CR + 0.6)) ** 2), 0)
    gul = (np.abs(np.sin(ang * 17 + 2.5 * fbm(X / 40, Y / 40, 3, 3))) - 0.5) * 2.2 * np.clip(R / 30, 0, 1) * np.clip(1 - R / 110, 0, 1)
    rough = 3.2 * fbm(X / 22, Y / 22, 6, 1) * np.clip(R / 25, 0.3, 1)
    plains = 4 * fbm(X / 90, Y / 90, 4, 9) + 1.5 * fbm(X / 12, Y / 12, 3, 5)
    Z = np.where(R < CR + 0.6, 40 + crater + rim, cone + rim + gul + rough * np.clip(cone / 40 + 0.2, 0, 1)) + plains * np.clip(R / 120, 0, 1)
    Z = np.maximum(Z, -3)
    verts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    idx = np.arange(n * n).reshape(n, n)
    faces = np.stack([idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()], 1)
    me = bpy.data.meshes.new('volcano')
    me.from_pydata(verts.tolist(), [], faces.tolist())
    me.update()
    for p in me.polygons: p.use_smooth = True
    # lava rivers: the gullies near the summit, a few of them only, as a colour attribute the material reads
    lava = np.clip((np.sin(ang * 17 + 2.5 * fbm(X / 40, Y / 40, 3, 3)) * -1 - 0.86) * 9, 0, 1)
    pick = np.clip(np.sin(ang * 3 + 0.7) * 2 - 0.6, 0, 1)
    lava *= pick * np.clip(1 - (R - CR) / 55, 0, 1) * (R > CR + 1.5)
    lava = np.maximum(lava, np.clip(1 - (R - CR) / 3.5, 0, 1) * (R > CR - 0.2))   # the glowing rim
    ca = me.color_attributes.new('lava', 'FLOAT_COLOR', 'POINT')
    col = np.zeros((n * n, 4), np.float32); col[:, 0] = lava.ravel(); col[:, 3] = 1
    ca.data.foreach_set('color', col.ravel())
    o = link(bpy.data.objects.new('Volcano', me))
    m, nt = mat('rock')
    out = N(nt, 'ShaderNodeOutputMaterial'); bs = N(nt, 'ShaderNodeBsdfPrincipled', Roughness=0.92)
    tc = N(nt, 'ShaderNodeTexCoord'); nz = N(nt, 'ShaderNodeTexNoise', noise_dimensions='3D', Scale=0.35, Detail=10.0)
    L(nt, tc.outputs['Object'], nz.inputs['Vector'])
    rr = ramp(nt, [(0.35, (0.018, 0.016, 0.016, 1)), (0.55, (0.06, 0.045, 0.04, 1)), (0.75, (0.16, 0.11, 0.09, 1))])
    L(nt, nz.outputs['Fac'], rr.inputs['Fac']); L(nt, rr.outputs['Color'], bs.inputs['Base Color'])
    bump = N(nt, 'ShaderNodeBump', Strength=0.6, Distance=0.6); L(nt, nz.outputs['Fac'], bump.inputs['Height']); L(nt, bump.outputs['Normal'], bs.inputs['Normal'])
    va = N(nt, 'ShaderNodeVertexColor', layer_name='lava'); sep = N(nt, 'ShaderNodeSeparateColor')
    L(nt, va.outputs['Color'], sep.inputs['Color'])
    ln = N(nt, 'ShaderNodeTexNoise', noise_dimensions='4D', Scale=1.6, Detail=6.0); L(nt, tc.outputs['Object'], ln.inputs['Vector']); anim_w(ln, 0.01)
    mul = N(nt, 'ShaderNodeMath', operation='MULTIPLY'); L(nt, sep.outputs['Red'], mul.inputs[0]); L(nt, ln.outputs['Fac'], mul.inputs[1])
    lr = ramp(nt, [(0.12, (0, 0, 0, 1)), (0.3, (1.0, 0.12, 0.01, 1)), (0.5, (1.0, 0.45, 0.05, 1)), (0.7, (1.0, 0.85, 0.4, 1))])
    L(nt, mul.outputs['Value'], lr.inputs['Fac']); L(nt, lr.outputs['Color'], bs.inputs['Emission Color'])
    bs.inputs['Emission Strength'].default_value = 14
    L(nt, bs.outputs['BSDF'], out.inputs['Surface'])
    me.materials.append(m)
    return o

def build_magma():
    bpy.ops.mesh.primitive_circle_add(vertices=96, radius=CR + 0.8, fill_type='NGON', location=(0, 0, 33.2))
    o = bpy.context.active_object; o.name = 'Magma'
    m, nt = mat('magma')
    out = N(nt, 'ShaderNodeOutputMaterial'); em = N(nt, 'ShaderNodeEmission')
    tc = N(nt, 'ShaderNodeTexCoord'); nz = N(nt, 'ShaderNodeTexNoise', noise_dimensions='4D', Scale=0.5, Detail=8.0, Roughness=0.6)
    L(nt, tc.outputs['Object'], nz.inputs['Vector']); anim_w(nz, 0.015)
    vo = N(nt, 'ShaderNodeTexVoronoi', voronoi_dimensions='4D', feature='DISTANCE_TO_EDGE', Scale=0.6); L(nt, tc.outputs['Object'], vo.inputs['Vector']); anim_w(vo, 0.006)
    mx = N(nt, 'ShaderNodeMath', operation='MULTIPLY'); L(nt, nz.outputs['Fac'], mx.inputs[0]); L(nt, vo.outputs['Distance'], mx.inputs[1])
    pw = N(nt, 'ShaderNodeMath', operation='POWER'); pw.inputs[1].default_value = 0.45; L(nt, mx.outputs['Value'], pw.inputs[0])
    r = ramp(nt, [(0.0, (1.0, 0.95, 0.6, 1)), (0.25, (1.0, 0.5, 0.05, 1)), (0.5, (0.7, 0.06, 0.0, 1)), (0.8, (0.05, 0.01, 0.0, 1))])
    L(nt, pw.outputs['Value'], r.inputs['Fac']); L(nt, r.outputs['Color'], em.inputs['Color'])
    em.inputs['Strength'].default_value = 7
    L(nt, em.outputs['Emission'], out.inputs['Surface'])
    o.data.materials.append(m)
    return o

# ------------------------------------------------------------------------------------------------- volumes
def volume_box(name, loc, dim, build):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    o = bpy.context.active_object; o.name = name; o.scale = dim
    m, nt = mat(name + 'Vol'); build(nt)
    o.data.materials.append(m)
    return o

def clouds_nodes(nt):
    out = N(nt, 'ShaderNodeOutputMaterial'); pv = N(nt, 'ShaderNodeVolumePrincipled')
    tc = N(nt, 'ShaderNodeTexCoord')
    mp = N(nt, 'ShaderNodeMapping'); mp.inputs['Scale'].default_value = (1, 1, 2.6)
    L(nt, tc.outputs['Object'], mp.inputs['Vector'])
    nz = N(nt, 'ShaderNodeTexNoise', noise_dimensions='4D', Scale=7.0, Detail=10.0, Roughness=0.6, Distortion=0.3)
    L(nt, mp.outputs['Vector'], nz.inputs['Vector']); anim_w(nz, 0.0025)
    # soft top and bottom of the cloud deck
    sz = N(nt, 'ShaderNodeSeparateXYZ'); L(nt, tc.outputs['Object'], sz.inputs['Vector'])
    ab = N(nt, 'ShaderNodeMath', operation='ABSOLUTE'); L(nt, sz.outputs['Z'], ab.inputs[0])
    fall = N(nt, 'ShaderNodeMapRange', **{'From Min': 0.18, 'From Max': 0.5, 'To Min': 1.0, 'To Max': 0.0}); L(nt, ab.outputs['Value'], fall.inputs['Value'])
    mr = N(nt, 'ShaderNodeMapRange', **{'From Min': 0.48, 'From Max': 0.6, 'To Min': 0.0, 'To Max': 1.0}); L(nt, nz.outputs['Fac'], mr.inputs['Value'])
    d = N(nt, 'ShaderNodeMath', operation='MULTIPLY'); L(nt, mr.outputs['Result'], d.inputs[0]); L(nt, fall.outputs['Result'], d.inputs[1])
    d2 = N(nt, 'ShaderNodeMath', operation='MULTIPLY'); d2.inputs[1].default_value = 0.25; L(nt, d.outputs['Value'], d2.inputs[0])
    L(nt, d2.outputs['Value'], pv.inputs['Density'])
    # red-white: white cloud, its underside warmed by the magma's glow
    cr = ramp(nt, [(0.0, (1.0, 0.42, 0.36, 1)), (0.55, (1.0, 0.86, 0.82, 1)), (1.0, (1.0, 0.97, 0.95, 1))])
    zr = N(nt, 'ShaderNodeMapRange', **{'From Min': -0.5, 'From Max': 0.5}); L(nt, sz.outputs['Z'], zr.inputs['Value']); L(nt, zr.outputs['Result'], cr.inputs['Fac'])
    L(nt, cr.outputs['Color'], pv.inputs['Color'])
    pv.inputs['Anisotropy'].default_value = 0.35
    L(nt, pv.outputs['Volume'], out.inputs['Volume'])

def plume_nodes(nt):
    out = N(nt, 'ShaderNodeOutputMaterial'); pv = N(nt, 'ShaderNodeVolumePrincipled')
    tc = N(nt, 'ShaderNodeTexCoord'); sz = N(nt, 'ShaderNodeSeparateXYZ'); L(nt, tc.outputs['Object'], sz.inputs['Vector'])
    # a column that widens as it rises, boiling upward
    mp = N(nt, 'ShaderNodeMapping'); L(nt, tc.outputs['Object'], mp.inputs['Vector'])
    dz = mp.inputs['Location'].driver_add('default_value', 2).driver; dz.expression = '-frame*0.004'
    nz = N(nt, 'ShaderNodeTexNoise', noise_dimensions='4D', Scale=4.0, Detail=8.0, Roughness=0.6, Distortion=0.4); L(nt, mp.outputs['Vector'], nz.inputs['Vector']); anim_w(nz, 0.004)
    xy = N(nt, 'ShaderNodeCombineXYZ'); L(nt, sz.outputs['X'], xy.inputs['X']); L(nt, sz.outputs['Y'], xy.inputs['Y'])
    ln = N(nt, 'ShaderNodeVectorMath', operation='LENGTH'); L(nt, xy.outputs['Vector'], ln.inputs[0])
    wid = N(nt, 'ShaderNodeMapRange', **{'From Min': -0.5, 'From Max': 0.5, 'To Min': 0.12, 'To Max': 0.48}); L(nt, sz.outputs['Z'], wid.inputs['Value'])
    q = N(nt, 'ShaderNodeMath', operation='DIVIDE'); L(nt, ln.outputs['Value'], q.inputs[0]); L(nt, wid.outputs['Result'], q.inputs[1])
    col = N(nt, 'ShaderNodeMapRange', **{'From Min': 1.0, 'From Max': 0.2}); L(nt, q.outputs['Value'], col.inputs['Value'])
    top = N(nt, 'ShaderNodeMapRange', **{'From Min': 0.5, 'From Max': 0.3}); L(nt, sz.outputs['Z'], top.inputs['Value'])
    nm = N(nt, 'ShaderNodeMapRange', **{'From Min': 0.42, 'From Max': 0.7}); L(nt, nz.outputs['Fac'], nm.inputs['Value'])
    m1 = N(nt, 'ShaderNodeMath', operation='MULTIPLY'); L(nt, col.outputs['Result'], m1.inputs[0]); L(nt, nm.outputs['Result'], m1.inputs[1])
    m2 = N(nt, 'ShaderNodeMath', operation='MULTIPLY'); L(nt, m1.outputs['Value'], m2.inputs[0]); L(nt, top.outputs['Result'], m2.inputs[1])
    m3 = N(nt, 'ShaderNodeMath', operation='MULTIPLY'); m3.inputs[1].default_value = 0.12; L(nt, m2.outputs['Value'], m3.inputs[0])
    L(nt, m3.outputs['Value'], pv.inputs['Density'])
    pv.inputs['Color'].default_value = (0.25, 0.22, 0.21, 1)
    # the base of the plume glows with the magma under it
    glow = N(nt, 'ShaderNodeMapRange', **{'From Min': -0.5, 'From Max': -0.25, 'To Min': 3.0, 'To Max': 0.0}); L(nt, sz.outputs['Z'], glow.inputs['Value'])
    gm = N(nt, 'ShaderNodeMath', operation='MULTIPLY'); L(nt, glow.outputs['Result'], gm.inputs[0]); L(nt, m2.outputs['Value'], gm.inputs[1])
    L(nt, gm.outputs['Value'], pv.inputs['Emission Strength'])
    pv.inputs['Emission Color'].default_value = (1.0, 0.25, 0.04, 1)
    L(nt, pv.outputs['Volume'], out.inputs['Volume'])

def haze_nodes(nt):
    out = N(nt, 'ShaderNodeOutputMaterial'); pv = N(nt, 'ShaderNodeVolumePrincipled')
    pv.inputs['Density'].default_value = 0.0004; pv.inputs['Color'].default_value = (1.0, 0.5, 0.3, 1); pv.inputs['Anisotropy'].default_value = 0.55
    L(nt, pv.outputs['Volume'], out.inputs['Volume'])

# ------------------------------------------------------------------------------------------------- sky, sun, lights
SUN_DIR = Vector((-0.5, 0.82, 0.3)).normalized()   # low, ahead-left of the camera when it looks up

def build_world():
    w = bpy.data.worlds.new('Dusk'); sc.world = w; w.use_nodes = True
    nt = w.node_tree; nt.nodes.clear()
    out = N(nt, 'ShaderNodeOutputWorld'); bg = N(nt, 'ShaderNodeBackground')
    sky = None
    try:
        sky = N(nt, 'ShaderNodeTexSky')
        for t in ('MULTIPLE_SCATTERING', 'NISHITA', 'SINGLE_SCATTERING'):
            try: sky.sky_type = t; break
            except Exception: pass
        sky.sun_elevation = math.asin(SUN_DIR.z); sky.sun_rotation = math.atan2(SUN_DIR.y, SUN_DIR.x) - math.pi / 2
        if hasattr(sky, 'sun_disc'): sky.sun_disc = False
        for a, v in (('air_density', 1.6), ('dust_density', 6.0), ('altitude', 800.0), ('sun_intensity', 0.6)):
            if hasattr(sky, a): setattr(sky, a, v)
        mix = N(nt, 'ShaderNodeMixRGB', blend_type='MULTIPLY'); mix.inputs['Fac'].default_value = 0.2
        mix.inputs['Color2'].default_value = (1.0, 0.6, 0.45, 1)
        L(nt, sky.outputs['Color'], mix.inputs['Color1']); L(nt, mix.outputs['Color'], bg.inputs['Color'])
        bg.inputs['Strength'].default_value = 0.07
    except Exception:
        bg.inputs['Color'].default_value = (0.5, 0.18, 0.15, 1)
    L(nt, bg.outputs['Background'], out.inputs['Surface'])

def build_lights():
    sun = bpy.data.lights.new('Sun', 'SUN'); sun.energy = 1.4; sun.color = (1.0, 0.45, 0.22); sun.angle = math.radians(1.5)
    o = link(bpy.data.objects.new('Sun', sun))
    o.rotation_euler = (-SUN_DIR).to_track_quat('-Z', 'Y').to_euler()
    lava = bpy.data.lights.new('CraterGlow', 'POINT'); lava.energy = 4e4; lava.color = (1.0, 0.32, 0.06); lava.shadow_soft_size = 6
    link(bpy.data.objects.new('CraterGlow', lava)).location = (0, 0, 38)
    fill = bpy.data.lights.new('Fill', 'SUN'); fill.energy = 0.25; fill.color = (0.55, 0.6, 1.0)
    f = link(bpy.data.objects.new('Fill', fill)); f.rotation_euler = (math.radians(50), 0, math.radians(-140))

# ------------------------------------------------------------------------------------------------- the dragon's path
# Key points in time (frame, position); a Catmull-Rom spline between them. Before frame 300 it waits deep inside.
DRAGON_KEYS = [
    (200, (0, 0, -40)), (300, (0, 0, -12)), (360, (0, 0, 22)), (395, (1.5, 1, 50)), (430, (4, 5, 70)),
    (470, (26, 16, 74)), (510, (44, -6, 66)), (548, (28, -30, 60)), (575, (-6, -40, 63)),
    (605, (-36, -40, 68)), (640, (-58, -8, 92)), (690, (-46, 40, 128)), (760, (-10, 120, 190)), (900, (60, 260, 300)),
]
KF = np.array([k[0] for k in DRAGON_KEYS], float); KP = np.array([k[1] for k in DRAGON_KEYS], float)

def path(t):
    t = float(np.clip(t, KF[0], KF[-1]))
    i = int(np.clip(np.searchsorted(KF, t) - 1, 0, len(KF) - 2))
    p0, p1, p2, p3 = KP[max(i - 1, 0)], KP[i], KP[i + 1], KP[min(i + 2, len(KP) - 1)]
    u = (t - KF[i]) / (KF[i + 1] - KF[i])
    u2, u3 = u * u, u * u * u
    p = 0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2 + (-p0 + 3 * p1 - 3 * p2 + p3) * u3)
    # a living serpent: a slow sideways weave on top of the path
    return p + np.array([math.sin(t * 0.11) * 1.4, math.cos(t * 0.09) * 1.4, math.sin(t * 0.07) * 0.8])

RINGS, SEG = 150, 14
SPACING = 0.42                 # body length = 63 units

def spine(f):
    ts = np.arange(f, f - 400, -0.2)
    P = np.array([path(t) for t in ts])
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1); s = np.concatenate([[0], np.cumsum(seg)])
    want = np.arange(RINGS) * SPACING
    out = np.stack([np.interp(want, s, P[:, k]) for k in range(3)], 1)
    return out

def frames_along(S):
    T = np.gradient(-S, axis=0)            # forward = toward the head (index 0)
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9
    up = np.array([0, 0, 1.0]); Nn = np.zeros_like(T); Bn = np.zeros_like(T)
    n0 = np.cross(T[0], up); n0 = n0 / (np.linalg.norm(n0) + 1e-9) if np.linalg.norm(n0) > 1e-4 else np.array([1, 0, 0.0])
    Nn[0] = n0
    for i in range(1, len(T)):              # parallel transport: no twisting
        n = Nn[i - 1] - np.dot(Nn[i - 1], T[i]) * T[i]
        Nn[i] = n / (np.linalg.norm(n) + 1e-9)
    Bn = np.cross(T, Nn)
    # make "up" (B) point skyward at the head so the face is the right way up
    if Bn[0][2] < 0: Nn, Bn = -Nn, -Bn
    return T, Nn, Bn

def radius(u):
    # neck -> chest -> long tapering tail
    if u < 0.05: return 1.25 + 4 * u
    if u < 0.22: return 1.45 + 0.75 * math.sin((u - 0.05) / 0.17 * math.pi / 2)
    return max(0.06, 2.2 * (1 - (u - 0.22) / 0.78) ** 1.35)

# ------------------------------------------------------------------------------------------------- dragon mesh
def dragon_geometry(f):
    S = spine(f); T, Nn, Bn = frames_along(S)
    verts, faces, uvs = [], [], []
    ring_idx = []
    for i in range(RINGS):
        u = i / (RINGS - 1); r = radius(u)
        # scales ripple along the body; a belly slightly flatter than the back
        r *= 1 + 0.05 * math.sin(i * 1.7 - f * 0.4)
        base = len(verts); ring_idx.append(base)
        for k in range(SEG):
            a = 2 * math.pi * k / SEG
            ca, sa = math.cos(a), math.sin(a)
            v = S[i] + Nn[i] * ca * r + Bn[i] * sa * r * (0.85 if sa < 0 else 1.0)
            verts.append(v); uvs.append((u * 30, k / SEG))
    for i in range(RINGS - 1):
        for k in range(SEG):
            a, b = ring_idx[i] + k, ring_idx[i] + (k + 1) % SEG
            faces.append((a, b, ring_idx[i + 1] + (k + 1) % SEG, ring_idx[i + 1] + k))
    tip = len(verts); verts.append(S[-1] - T[-1] * 0.8); uvs.append((30, 0.5))
    for k in range(SEG): faces.append((ring_idx[-1] + k, ring_idx[-1] + (k + 1) % SEG, tip))
    # ---- the head: a wedge skull, a snout, an opening jaw, horns, glowing eyes, in the frame of the first ring
    h0, t0, n0, b0 = S[0], T[0], Nn[0], Bn[0]
    def P(x, y, z): return h0 + t0 * x + n0 * y + b0 * z      # x forward, y side, z up
    roar = roar_amount(f)
    jaw = math.radians(8 + 38 * roar)
    skull = [(0.0, 1.35, 1.25), (1.3, 1.45, 1.3), (2.6, 1.2, 1.05), (3.8, 0.85, 0.75), (4.9, 0.6, 0.55), (5.5, 0.35, 0.35)]
    head_rings = []
    for x, wy, hz in skull:
        base = len(verts); head_rings.append(base)
        for k in range(SEG):
            a = 2 * math.pi * k / SEG; ca, sa = math.cos(a), math.sin(a)
            if sa >= 0: verts.append(P(x, ca * wy, sa * hz + 0.25));
            else: verts.append(P(x, ca * wy, sa * 0.35 + 0.25))
            uvs.append((x, k / SEG))
    # bridge neck ring 0 -> first skull ring
    for k in range(SEG):
        faces.append((ring_idx[0] + k, ring_idx[0] + (k + 1) % SEG, head_rings[0] + (k + 1) % SEG, head_rings[0] + k))
    for j in range(len(head_rings) - 1):
        for k in range(SEG):
            faces.append((head_rings[j] + k, head_rings[j] + (k + 1) % SEG, head_rings[j + 1] + (k + 1) % SEG, head_rings[j + 1] + k))
    nose = len(verts); verts.append(P(5.9, 0, 0.3)); uvs.append((6, 0.5))
    for k in range(SEG): faces.append((head_rings[-1] + k, head_rings[-1] + (k + 1) % SEG, nose))
    # lower jaw, hinged at x=1.0, rotated down by the roar
    cj, sj = math.cos(jaw), math.sin(jaw)
    def J(x, y, z):
        xx, zz = x - 1.0, z
        return P(1.0 + xx * cj + zz * sj, y, -xx * sj + zz * cj)
    jaw_pts = [(1.0, 1.15), (2.4, 1.0), (3.6, 0.7), (4.7, 0.45), (5.3, 0.25)]
    jr = []
    for x, wy in jaw_pts:
        base = len(verts); jr.append(base)
        for k in range(8):
            a = math.pi + math.pi * k / 7
            verts.append(J(x, math.cos(a) * wy, math.sin(a) * 0.55 + 0.1)); uvs.append((x, k / 8))
    for j in range(len(jr) - 1):
        for k in range(7): faces.append((jr[j] + k, jr[j] + k + 1, jr[j + 1] + k + 1, jr[j + 1] + k))
    # horns: swept back and up
    for side in (-1, 1):
        base = len(verts)
        for k in range(6):
            a = 2 * math.pi * k / 6
            verts.append(P(0.9, side * 0.9 + math.cos(a) * 0.32, 1.3 + math.sin(a) * 0.32)); uvs.append((0, k / 6))
        tipv = len(verts); verts.append(P(-2.8, side * 1.9, 3.4)); uvs.append((1, 0))
        for k in range(6): faces.append((base + k, base + (k + 1) % 6, tipv))
    # spines down the back
    for i in range(4, int(RINGS * 0.85), 5):
        u = i / (RINGS - 1); r = radius(u); hgt = r * (1.1 if u < 0.5 else 0.8)
        top = S[i] + Bn[i] * r * 0.95
        a1 = len(verts); verts += [top + T[i] * 0.45, top - T[i] * 0.45 + Nn[i] * 0.25, top - T[i] * 0.45 - Nn[i] * 0.25, top - T[i] * 0.9 + Bn[i] * hgt]
        uvs += [(u * 30, 0)] * 4
        faces += [(a1, a1 + 1, a1 + 3), (a1 + 2, a1, a1 + 3), (a1 + 1, a1 + 2, a1 + 3)]
    # four legs, paddling through the air, three claws each
    def tube(pts, rads, n=6):
        base = len(verts)
        for (pp, rr), (tt) in zip(zip(pts, rads), range(len(pts))):
            d = pts[min(tt + 1, len(pts) - 1)] - pts[max(tt - 1, 0)]; d = d / (np.linalg.norm(d) + 1e-9)
            a1 = np.cross(d, [0, 0, 1.0]); a1 = a1 / (np.linalg.norm(a1) + 1e-9); a2 = np.cross(d, a1)
            for k in range(n):
                ang = 2 * math.pi * k / n
                verts.append(pp + a1 * math.cos(ang) * rr + a2 * math.sin(ang) * rr); uvs.append((tt, k / n))
        for j in range(len(pts) - 1):
            for k in range(n):
                faces.append((base + j * n + k, base + j * n + (k + 1) % n, base + (j + 1) * n + (k + 1) % n, base + (j + 1) * n + k))
    for li, ring in enumerate((24, 72)):
        r = radius(ring / (RINGS - 1))
        for side in (-1, 1):
            ph = f * 0.18 + li * 1.6 + (0 if side > 0 else math.pi)
            hip = S[ring] + Nn[ring] * side * r * 0.75 - Bn[ring] * r * 0.35
            knee = hip + Nn[ring] * side * 1.9 - Bn[ring] * 1.2 + T[ring] * math.sin(ph) * 1.3
            foot = knee - Bn[ring] * 1.5 + T[ring] * (0.9 + math.cos(ph) * 0.6) + Nn[ring] * side * 0.3
            tube([hip, knee, foot], [r * 0.42, r * 0.3, r * 0.22])
            for c in (-1, 0, 1):
                tip = foot + T[ring] * 0.9 + Nn[ring] * c * 0.45 - Bn[ring] * 0.5
                b0 = len(verts)
                verts += [foot + Nn[ring] * c * 0.2 + Bn[ring] * 0.12, foot + Nn[ring] * c * 0.2 - Bn[ring] * 0.12, foot + Nn[ring] * (c * 0.2 + 0.12), tip]
                uvs += [(0, 0)] * 4
                faces += [(b0, b0 + 1, b0 + 3), (b0 + 1, b0 + 2, b0 + 3), (b0 + 2, b0, b0 + 3)]
    eyes = [P(2.7, s * 0.95, 0.95) for s in (-1, 1)]
    return verts, faces, uvs, S, T, Nn, Bn, eyes

def whisker_geometry(f, S, T, Nn, Bn):
    # two long glowing whiskers from the snout that trail back along the dragon's own path
    verts, faces = [], []
    h0, t0, n0, b0 = S[0], T[0], Nn[0], Bn[0]
    for side in (-1, 1):
        pts = [h0 + t0 * 5.2 + n0 * side * 0.55 + b0 * 0.2]
        for i in range(1, 46):
            fall = i / 45
            w = math.sin(f * 0.15 + i * 0.35 + side) * 0.5 * fall
            pts.append(S[i] + Nn[i] * side * (1.6 + 2.5 * fall + w) + Bn[i] * (0.4 - 1.5 * fall))
        base = len(verts)
        for j, p in enumerate(pts):
            rr = 0.09 * (1 - j / len(pts)) + 0.02
            verts += [p + b0 * rr, p - b0 * rr + n0 * rr, p - b0 * rr - n0 * rr]
        for j in range(len(pts) - 1):
            for k in range(3):
                faces.append((base + j * 3 + k, base + j * 3 + (k + 1) % 3, base + (j + 1) * 3 + (k + 1) % 3, base + (j + 1) * 3 + k))
    return verts, faces

def roar_amount(f):
    # it roars as it clears the crater and again as it turns away toward the sun
    def bump(c, w): return math.exp(-((f - c) / w) ** 2)
    return min(1.0, bump(425, 22) + 0.8 * bump(612, 18))

def shell_geometry(f, S, Nn, Bn, grow=1.4):
    verts, faces = [], []
    SG = 24
    for i in range(0, RINGS):
        u = i / (RINGS - 1); r = radius(u) * grow + 0.2
        for k in range(SG):
            a = 2 * math.pi * k / SG + f * 0.05
            verts.append(S[i] + Nn[i] * math.cos(a) * r + Bn[i] * math.sin(a) * r)
    n = len(verts) // SG
    for i in range(n - 1):
        for k in range(SG):
            faces.append((i * SG + k, i * SG + (k + 1) % SG, (i + 1) * SG + (k + 1) % SG, (i + 1) * SG + k))
    return verts, faces

def spark_geometry(f, S, T, Nn, Bn, n=2200):
    rs = np.random.default_rng(int(f * 7) + 3)
    i = rs.integers(0, RINGS, n); a = rs.uniform(0, 2 * np.pi, n)
    r = np.array([radius(k / (RINGS - 1)) for k in range(RINGS)])[i] * rs.uniform(0.9, 1.9, n)
    trail = rs.exponential(1.0, n)[:, None] * (-T[i]) * 1.2 + np.array([0, 0, 1.0]) * rs.exponential(0.6, n)[:, None]
    P = S[i] + Nn[i] * (np.cos(a) * r)[:, None] + Bn[i] * (np.sin(a) * r)[:, None] + trail
    sz = rs.uniform(0.02, 0.07, n) * (1.3 - i / RINGS)
    off = np.array([[1, 0, 0], [-1, 1, 0], [-1, -1, 0], [0, 0, 2.4]], float)
    V = (P[:, None, :] + off[None, :, :] * sz[:, None, None]).reshape(-1, 3)
    b = np.arange(n)[:, None] * 4
    F = np.concatenate([b + [0, 1, 2], b + [0, 1, 3], b + [1, 2, 3], b + [2, 0, 3]], 0)
    return V, F.tolist()

def wing_geometry(f, S, T, Nn, Bn):
    verts, faces = [], []
    i = 18; root = S[i]; t, n, b = T[i], Nn[i], Bn[i]
    flap = math.sin(f * 0.21) * 0.75 + 0.15
    for side in (-1, 1):
        # four fingers fanned back; the membrane between them
        tips = []
        for j, (ang, ln) in enumerate(((-0.15, 15.0), (0.35, 13.5), (0.8, 11.5), (1.25, 8.5))):
            d = (n * side * math.cos(ang) - t * math.sin(ang))
            up = b * math.sin(flap) * ln * 0.9
            tips.append(root + d * ln * math.cos(flap * 0.6) + up + b * 1.2)
        elbow = root + n * side * 5.5 + b * (1.5 + math.sin(flap) * 4.0) + t * 0.6
        base = len(verts)
        verts += [root + b * 1.0 + t * 1.2, elbow] + tips + [root - t * 6.0 + b * 0.6]
        r0, el = base, base + 1
        tp = [base + 2 + j for j in range(4)]; back = base + 6
        faces += [(r0, el, tp[0]), (r0, tp[0], tp[1]), (r0, tp[1], tp[2]), (r0, tp[2], tp[3]), (r0, tp[3], back)]
    return verts, faces

DRAGON = {}

def make_mesh_obj(name, material, shadow=False):
    me = bpy.data.meshes.new(name); o = link(bpy.data.objects.new(name, me)); me.materials.append(material)
    o.visible_shadow = shadow
    return o

def set_mesh(o, verts, faces, uvs=None):
    me = o.data; me.clear_geometry()
    if len(verts) == 0: return
    me.from_pydata([tuple(v) for v in verts], [], [tuple(int(x) for x in fc) for fc in faces])
    if uvs is not None:
        uvl = me.uv_layers.new(name='UVMap')
        loops = np.zeros(len(me.loops) * 2, np.float32)
        vi = np.zeros(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', vi)
        uv = np.array(uvs, np.float32)[vi]; uvl.data.foreach_set('uv', uv.ravel())
    for p in me.polygons: p.use_smooth = True
    me.update()

def dragon_material():
    m, nt = mat('lava_skin')
    out = N(nt, 'ShaderNodeOutputMaterial'); bs = N(nt, 'ShaderNodeBsdfPrincipled', Roughness=0.85, Metallic=0.0); bs.inputs['Specular IOR Level'].default_value = 0.15
    uv = N(nt, 'ShaderNodeUVMap'); mp = N(nt, 'ShaderNodeMapping'); mp.inputs['Scale'].default_value = (1.0, 6.0, 1.0)
    L(nt, uv.outputs['UV'], mp.inputs['Vector'])
    vo = N(nt, 'ShaderNodeTexVoronoi', voronoi_dimensions='3D', feature='DISTANCE_TO_EDGE', Scale=5.5); L(nt, mp.outputs['Vector'], vo.inputs['Vector'])
    nz = N(nt, 'ShaderNodeTexNoise', noise_dimensions='4D', Scale=3.0, Detail=6.0); L(nt, mp.outputs['Vector'], nz.inputs['Vector']); anim_w(nz, 0.05)
    crack = N(nt, 'ShaderNodeMapRange', **{'From Min': 0.0, 'From Max': 0.03, 'To Min': 1.0, 'To Max': 0.0}); L(nt, vo.outputs['Distance'], crack.inputs['Value'])
    pulse = N(nt, 'ShaderNodeMath', operation='MULTIPLY'); L(nt, crack.outputs['Result'], pulse.inputs[0]); L(nt, nz.outputs['Fac'], pulse.inputs[1])
    pk = N(nt, 'ShaderNodeMath', operation='MULTIPLY'); pk.inputs[1].default_value = 1.9; L(nt, pulse.outputs['Value'], pk.inputs[0])
    er = ramp(nt, [(0.0, (0, 0, 0, 1)), (0.25, (0.9, 0.08, 0.0, 1)), (0.6, (1.0, 0.45, 0.04, 1)), (0.95, (1.0, 0.9, 0.5, 1))])
    L(nt, pk.outputs['Value'], er.inputs['Fac']); L(nt, er.outputs['Color'], bs.inputs['Emission Color'])
    bs.inputs['Emission Strength'].default_value = 14
    bs.inputs['Base Color'].default_value = (0.012, 0.008, 0.007, 1)
    # a hot rim light all round the silhouette: the dragon is made of fire
    fr = N(nt, 'ShaderNodeLayerWeight', Blend=0.2); fe = N(nt, 'ShaderNodeEmission', Strength=6.0); fe.inputs['Color'].default_value = (1.0, 0.33, 0.04, 1)
    ad = N(nt, 'ShaderNodeAddShader'); mixf = N(nt, 'ShaderNodeMixShader')
    L(nt, fr.outputs['Facing'], mixf.inputs['Fac']); L(nt, bs.outputs['BSDF'], mixf.inputs[1])
    L(nt, bs.outputs['BSDF'], ad.inputs[0]); L(nt, fe.outputs['Emission'], ad.inputs[1]); L(nt, ad.outputs['Shader'], mixf.inputs[2])
    L(nt, mixf.outputs['Shader'], out.inputs['Surface'])
    return m

def fire_material(name, strength=18.0, alpha=0.85, scale=1.4):
    m, nt = mat(name)
    try: m.surface_render_method = 'BLENDED'
    except Exception: pass
    out = N(nt, 'ShaderNodeOutputMaterial'); em = N(nt, 'ShaderNodeEmission', Strength=strength); tr = N(nt, 'ShaderNodeBsdfTransparent'); mx = N(nt, 'ShaderNodeMixShader')
    tc = N(nt, 'ShaderNodeTexCoord')
    nz = N(nt, 'ShaderNodeTexNoise', noise_dimensions='4D', Scale=scale, Detail=12.0, Roughness=0.62, Distortion=2.2)
    L(nt, tc.outputs['Object'], nz.inputs['Vector']); anim_w(nz, 0.09)
    r = ramp(nt, [(0.42, (0.0, 0.0, 0.0, 1)), (0.5, (0.75, 0.05, 0.0, 1)), (0.6, (1.0, 0.38, 0.02, 1)), (0.72, (1.0, 0.8, 0.3, 1)), (0.85, (1.0, 0.97, 0.85, 1))])
    L(nt, nz.outputs['Fac'], r.inputs['Fac']); L(nt, r.outputs['Color'], em.inputs['Color'])
    al = N(nt, 'ShaderNodeMapRange', **{'From Min': 0.44, 'From Max': 0.62, 'To Min': 0.0, 'To Max': alpha}); L(nt, nz.outputs['Fac'], al.inputs['Value'])
    L(nt, al.outputs['Result'], mx.inputs['Fac']); L(nt, tr.outputs['BSDF'], mx.inputs[1]); L(nt, em.outputs['Emission'], mx.inputs[2])
    L(nt, mx.outputs['Shader'], out.inputs['Surface'])
    return m

def ember_material():
    m, nt = mat('ember')
    out = N(nt, 'ShaderNodeOutputMaterial'); em = N(nt, 'ShaderNodeEmission', Strength=40.0); em.inputs['Color'].default_value = (1.0, 0.5, 0.1, 1)
    L(nt, em.outputs['Emission'], out.inputs['Surface']); return m

def eye_material():
    m, nt = mat('eye')
    out = N(nt, 'ShaderNodeOutputMaterial'); em = N(nt, 'ShaderNodeEmission', Strength=60.0); em.inputs['Color'].default_value = (1.0, 0.85, 0.35, 1)
    L(nt, em.outputs['Emission'], out.inputs['Surface']); return m

def breath_geometry(f, S, T, Bn):
    a = roar_amount(f)
    if a < 0.05: return [], []
    head = S[0] + T[0] * 5.0 + Bn[0] * 0.1
    d = (T[0] + Bn[0] * 0.12); d /= np.linalg.norm(d)
    side = np.cross(d, [0, 0, 1.0]); side /= np.linalg.norm(side) + 1e-9; up = np.cross(side, d)
    length = 6 + 30 * a; verts, faces = [], []
    rings, seg = 14, 12
    for i in range(rings):
        u = i / (rings - 1); rr = 0.5 + u * (2.0 + 7.0 * a) * (1 - 0.3 * u)
        c = head + d * length * u + up * (u * u * 2.5)
        for k in range(seg):
            ang = 2 * math.pi * k / seg + i * 0.4 + f * 0.3
            wob = 1 + 0.25 * math.sin(ang * 3 + f * 0.5 + i)
            verts.append(c + side * math.cos(ang) * rr * wob + up * math.sin(ang) * rr * wob)
    for i in range(rings - 1):
        for k in range(seg):
            faces.append((i * seg + k, i * seg + (k + 1) % seg, (i + 1) * seg + (k + 1) % seg, (i + 1) * seg + k))
    return verts, faces

def ember_geometry(f, S):
    # sparks shed by the body: each spawned at a past frame from the body point then, drifting up and fading out
    verts, faces = [], []
    if f < 360: return verts, faces
    rs = np.random.default_rng(11)
    for e in range(420):
        born = f - rs.uniform(0, 60)
        if born < 360: continue
        idx = int(rs.uniform(0, RINGS * 0.8))
        p0 = np.array(path(born)) if idx == 0 else spine_point_cache(born, idx)
        age = f - born
        vel = rs.normal(0, 0.06, 3) + np.array([0, 0, 0.09])
        p = p0 + vel * age + rs.normal(0, 1.0, 3)
        s = 0.12 * max(0.0, 1 - age / 60)
        if s <= 0.01: continue
        b = len(verts)
        verts += [p + np.array([s, 0, 0]), p + np.array([-s, s, 0]), p + np.array([-s, -s, 0]), p + np.array([0, 0, s * 2.2])]
        faces += [(b, b + 1, b + 2), (b, b + 1, b + 3), (b + 1, b + 2, b + 3), (b + 2, b, b + 3)]
    return verts, faces

_SPC = {}
def spine_point_cache(t, idx):
    key = round(t * 2) / 2
    if key not in _SPC:
        if len(_SPC) > 400: _SPC.clear()
        _SPC[key] = spine(key)
    return _SPC[key][idx]

# ------------------------------------------------------------------------------------------------- the jhumka
JH_RISE = (762, 846)            # it rises out of the crater
def build_jhumka():
    img = bpy.data.images.load(os.path.join(ROOT, 'assets', 'p1.png'))
    w, h = img.size; asp = w / h
    H_ = 14.0; W_ = H_ * asp
    me = bpy.data.meshes.new('jhumka')
    me.from_pydata([(-W_ / 2, 0, 0), (W_ / 2, 0, 0), (W_ / 2, 0, H_), (-W_ / 2, 0, H_)], [], [(0, 1, 2, 3)])
    uvl = me.uv_layers.new(name='UVMap'); uvl.data.foreach_set('uv', [0, 0, 1, 0, 1, 1, 0, 1]); me.update()
    root = link(bpy.data.objects.new('Jhumka', me)); root.visible_shadow = False
    m = jhumka_material(img); me.materials.append(m)
    tc = root.constraints.new('TRACK_TO'); tc.target = bpy.data.objects['Camera']; tc.track_axis = 'TRACK_NEGATIVE_Y'; tc.up_axis = 'UP_Z'
    return root, m

def jhumka_material(img):
    m, nt = mat('jhumka')
    try: m.surface_render_method = 'BLENDED'
    except Exception: pass
    out = N(nt, 'ShaderNodeOutputMaterial'); bs = N(nt, 'ShaderNodeBsdfPrincipled', Roughness=0.5)
    tx = N(nt, 'ShaderNodeTexImage'); tx.image = img
    L(nt, tx.outputs['Color'], bs.inputs['Base Color']); L(nt, tx.outputs['Alpha'], bs.inputs['Alpha'])
    # molten heat: white-hot when it leaves the magma, cooling to the real metal; the bright metal glows longest
    heat = N(nt, 'ShaderNodeValue'); heat.name = 'HEAT'
    bw = N(nt, 'ShaderNodeRGBToBW'); L(nt, tx.outputs['Color'], bw.inputs['Color'])
    hr = ramp(nt, [(0.0, (0.6, 0.04, 0.0, 1)), (0.45, (1.0, 0.35, 0.03, 1)), (0.8, (1.0, 0.75, 0.3, 1)), (1.0, (1.0, 0.97, 0.85, 1))])
    hm = N(nt, 'ShaderNodeMath', operation='MULTIPLY'); L(nt, bw.outputs['Val'], hm.inputs[0]); L(nt, heat.outputs['Value'], hm.inputs[1])
    L(nt, hm.outputs['Value'], hr.inputs['Fac']); L(nt, hr.outputs['Color'], bs.inputs['Emission Color'])
    es = N(nt, 'ShaderNodeMath', operation='MULTIPLY'); es.inputs[1].default_value = 9; L(nt, hm.outputs['Value'], es.inputs[0])
    L(nt, es.outputs['Value'], bs.inputs['Emission Strength'])
    # and its own light: a soft rim so the real metal reads against the dark
    L(nt, bs.outputs['BSDF'], out.inputs['Surface'])
    for fr, v in ((1, 1.0), (JH_RISE[0], 1.0), (JH_RISE[0] + 30, 0.8), (JH_RISE[1], 0.35), (END, 0.12)):
        heat.outputs[0].default_value = v; heat.outputs[0].keyframe_insert('default_value', frame=fr)
    return m

# ------------------------------------------------------------------------------------------------- camera
def build_camera():
    cam = bpy.data.cameras.new('Cam'); cam.lens = 24; cam.clip_start = 0.3; cam.clip_end = 3000
    cam.sensor_fit = 'VERTICAL'; cam.sensor_height = 24
    cam.dof.use_dof = False
    co = link(bpy.data.objects.new('Camera', cam)); sc.camera = co
    tgt = link(bpy.data.objects.new('CamTarget', None))
    tc = co.constraints.new('TRACK_TO'); tc.target = tgt; tc.track_axis = 'TRACK_NEGATIVE_Z'; tc.up_axis = 'UP_Y'
    return co, tgt, cam

# (frame, camera position, look-at, lens) - Bezier-smoothed keys; the dragon pass frames follow its path
def dragon_head_at(f): return tuple(spine(f)[0])
SHOTS = [
    (1,   (6, -40, 190), (-300, 340, 196), 22),       # inside the red-white clouds, looking down
    (40,  (5, -46, 178), (-220, 260, 150), 22),
    (90,  (4, -55, 140), (0, -10, 40), 22),
    (150, (0, -105, 92), (0, 0, 32), 26),         # below the deck: the volcano appears
    (260, (-92, -112, 36), (0, 0, 32), 30),       # slid to the side: the whole mountain in profile
    (360, (-62, -88, 34), (0, 0, 44), 30),        # pushing in, the crater rumbles
    (430, (-55, -80, 36), (2, 3, 62), 28),        # the dragon bursts out - tilt up with it
    (500, (-42, -78, 40), (40, 4, 66), 26),       # it circles
    (548, (-26, -70, 46), (20, -40, 58), 24),     # it comes toward us
    (578, (-14, -62, 50), (-6, -54, 56), 20),     # past the lens
    (612, (-16, -60, 50), (-50, -10, 82), 22),    # we turn to follow it
    (650, (-14, -58, 46), (-14 - 150, -58 + 246, 46 + 90), 24),    # up to the sky and the sun
    (690, (40, -60, 14), (0, 0, 40), 26),         # down to the base, C
    (705, (56, -46, 6), (0, 0, 40), 24),          # C
    (760, (9, -8, 46), (0, 0, 40), 22),           # up the flank to A
    (790, (4, -15, 52), (0, 0, 34), 22),       # look into the mouth
    (830, (52, -48, 14), (0, 0, 52), 46),         # back at C, a long lens up at the summit: the jhumka rises
    (912, (49, -45, 15), (0, 0, 53), 50),
]

def animate_camera(co, tgt, cam):
    for f, p, l, lens in SHOTS:
        co.location = p; co.keyframe_insert('location', frame=f)
        tgt.location = l; tgt.keyframe_insert('location', frame=f)
        cam.lens = lens; cam.keyframe_insert('lens', frame=f)
    for ob in (co, tgt, cam):
        ad = ob.animation_data
        if not ad or not ad.action: continue
        for fc in getattr(ad.action, 'fcurves', []):
            for kp in fc.keyframe_points: kp.interpolation = 'BEZIER'; kp.handle_left_type = kp.handle_right_type = 'AUTO_CLAMPED'
    # handheld micro-shake that grows when the dragon is close, and a rumble before it bursts out
    for ax in range(3):
        fc = co.driver_add('delta_location', ax); d = fc.driver
        d.expression = f'shake(frame,{ax})'

def shake(frame, ax):
    near = math.exp(-((frame - 575) / 25) ** 2) * 0.35 + math.exp(-((frame - 420) / 40) ** 2) * 0.5 + 0.05
    return near * (math.sin(frame * (1.7 + ax * 0.31) + ax * 2) * 0.6 + math.sin(frame * (3.9 + ax * 0.7)) * 0.4)
bpy.app.driver_namespace['shake'] = shake

# ------------------------------------------------------------------------------------------------- the words
def build_text(co):
    try: font = bpy.data.fonts.load(FONT)
    except Exception: font = None
    m, nt = mat('words')
    try: m.surface_render_method = 'BLENDED'
    except Exception: pass
    out = N(nt, 'ShaderNodeOutputMaterial'); em = N(nt, 'ShaderNodeEmission', Strength=3.5); em.inputs['Color'].default_value = (1.0, 0.82, 0.55, 1)
    tr = N(nt, 'ShaderNodeBsdfTransparent'); mx = N(nt, 'ShaderNodeMixShader'); val = N(nt, 'ShaderNodeValue'); val.name = 'ALPHA'
    L(nt, val.outputs['Value'], mx.inputs['Fac']); L(nt, tr.outputs['BSDF'], mx.inputs[1]); L(nt, em.outputs['Emission'], mx.inputs[2]); L(nt, mx.outputs['Shader'], out.inputs['Surface'])
    for fr, v in ((1, 0), (850, 0), (868, 1), (END, 1)):
        val.outputs[0].default_value = v; val.outputs[0].keyframe_insert('default_value', frame=fr)
    objs = []
    for i, (line, y, size) in enumerate((('These earrings are', -0.78, 0.1), ('as hot as you.', -1.0, 0.16))):
        cu = bpy.data.curves.new(f'T{i}', 'FONT'); cu.body = line; cu.align_x = 'CENTER'; cu.align_y = 'CENTER'; cu.size = size
        if font: cu.font = font
        t = link(bpy.data.objects.new(f'Text{i}', cu)); t.data.materials.append(m)
        t.parent = co
        t.location = (0, y - 0.06, -6.0); t.keyframe_insert('location', frame=850 + i * 8)
        t.location = (0, y, -6.0); t.keyframe_insert('location', frame=872 + i * 8)
        objs.append(t)
    return objs

# ------------------------------------------------------------------------------------------------- build everything
build_world(); build_lights()
volcano = build_volcano(); magma = build_magma()
clouds = volume_box('Clouds', (0, 0, 150), (700, 700, 44), clouds_nodes)
plume = volume_box('Plume', (0, 0, 90), (70, 70, 110), plume_nodes)
haze = volume_box('Haze', (0, 0, 60), (900, 900, 120), haze_nodes)
co, tgt, cam = build_camera(); animate_camera(co, tgt, cam)
jh, jh_mat = build_jhumka()
texts = build_text(co)

skin = dragon_material(); fire = fire_material('wingfire', 12, 0.8, 0.9); breath = fire_material('breath', 26, 1.0, 0.7); aura = fire_material('aura', 14, 0.92, 0.9)
D = {'body': make_mesh_obj('Dragon', skin), 'wings': make_mesh_obj('Sparks', ember_material()), 'breath': make_mesh_obj('Breath', breath),
     'embers': make_mesh_obj('Embers', ember_material()), 'eyes': make_mesh_obj('Eyes', eye_material()), 'whisk': make_mesh_obj('Whiskers', fire_material('whisk', 10, 1.0, 2.0)), 'aura': make_mesh_obj('Aura', aura)}
dlight = bpy.data.lights.new('DragonGlow', 'POINT'); dlight.energy = 0; dlight.color = (1.0, 0.4, 0.08); dlight.shadow_soft_size = 4
D['light'] = link(bpy.data.objects.new('DragonGlow', dlight))
jlight = bpy.data.lights.new('JhumkaGlow', 'POINT'); jlight.energy = 0; jlight.color = (1.0, 0.45, 0.1)
D['jlight'] = link(bpy.data.objects.new('JhumkaGlow', jlight))

def jhumka_pose(f):
    p = min(1.0, max(0.0, (f - JH_RISE[0]) / (JH_RISE[1] - JH_RISE[0])))
    e = 1 - (1 - p) ** 3
    z = 20 + e * 25 + math.sin(f * 0.05) * 0.3 * p
    return Vector((0, 0, z)), math.radians(f * 0.35), e

def update(scene, depsgraph=None):
    f = scene.frame_current + getattr(scene, 'frame_subframe', 0.0)
    visible = 300 <= f <= 760
    if visible:
        verts, faces, uvs, S, T, Nn, Bn, eyes = dragon_geometry(f)
        set_mesh(D['body'], verts, faces, uvs)
        wv, wf = spark_geometry(f, S, T, Nn, Bn); set_mesh(D['wings'], wv, wf)
        bv, bf = breath_geometry(f, S, T, Bn); set_mesh(D['breath'], bv, bf)
        sv, sf = shell_geometry(f, S, Nn, Bn); set_mesh(D['aura'], sv, sf)
        ev, efc = ember_geometry(f, S); set_mesh(D['embers'], ev, efc)
        eyv, eyf = [], []
        for e in eyes:
            b = len(eyv); s = 0.28
            eyv += [e + np.array(d) * s for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]
            eyf += [(b, b + 2, b + 4), (b + 2, b + 1, b + 4), (b + 1, b + 3, b + 4), (b + 3, b, b + 4), (b + 2, b, b + 5), (b + 1, b + 2, b + 5), (b + 3, b + 1, b + 5), (b, b + 3, b + 5)]
        set_mesh(D['eyes'], eyv, eyf)
        wv2, wf2 = whisker_geometry(f, S, T, Nn, Bn); set_mesh(D['whisk'], wv2, wf2)
        D['light'].location = Vector(S[10]); D['light'].data.energy = 4e4 * min(1.0, (f - 330) / 40) if f > 330 else 0
    else:
        for k in ('body', 'wings', 'breath', 'embers', 'eyes', 'aura', 'whisk'): set_mesh(D[k], [], [])
        D['light'].data.energy = 0
    pos, rot, e = jhumka_pose(f)
    jh.location = pos
    D['jlight'].location = pos + Vector((14, -16, 12)); D['jlight'].data.energy = 3e4 * e
    jh.hide_render = jh.hide_viewport = f < JH_RISE[0] - 2

bpy.app.handlers.frame_change_pre.clear()
bpy.app.handlers.frame_change_pre.append(update)

# ------------------------------------------------------------------------------------------------- render settings
r = sc.render
for eng in ('BLENDER_EEVEE', 'BLENDER_EEVEE_NEXT'):
    try: r.engine = eng; break
    except Exception: pass
r.resolution_x, r.resolution_y, r.resolution_percentage = W, H, 100
r.threads_mode = 'FIXED'; r.threads = 4
ee = sc.eevee
for a, v in (('taa_render_samples', 16), ('use_shadows', True), ('use_volumetric_shadows', True), ('volumetric_tile_size', '4'),
             ('volumetric_samples', 48), ('volumetric_start', 0.5), ('volumetric_end', 900.0), ('volumetric_light_clamp', 0.0),
             ('volumetric_ray_depth', 8), ('use_raytracing', False), ('use_gtao', True), ('shadow_ray_count', 1), ('shadow_step_count', 6)):
    if hasattr(ee, a):
        try: setattr(ee, a, v)
        except Exception as ex: print('eevee', a, ex)
try:
    r.use_motion_blur = False; r.motion_blur_shutter = 0.5
except Exception: pass
vs = sc.view_settings
try: vs.view_transform = 'Standard'
except Exception: pass
for lk in ('Medium High Contrast', 'None'):
    try: vs.look = lk; break
    except Exception: pass
vs.exposure = -1.2
r.image_settings.file_format = 'PNG'; r.image_settings.color_depth = '8'
r.filepath = os.path.join(ROOT, 'frames', 'f_')
sc.frame_set(1)
print('VOLCANO SCENE READY')
