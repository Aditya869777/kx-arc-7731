"""
atmosphere.py - the sky, the sun, the clouds, the volcano's plume, its lightning, the haze and the falling ash.

Clouds are never shapes: every cloud is a volume whose density is computed per point the way game and film cloud
renderers do it -
    a billowy base shape (inverted Worley cells blended with fBm),
    a height profile (flat base, rounded towering tops),
    coverage that varies across the sky (so there are gaps, banks and lone towers),
    erosion by finer noise at the edges (wisps), and wind that moves all of it.
They are lit by a low sunset sun (forward scattering gives the silver linings) and warmed red from below by the
volcano, so the deck reads white on top and red underneath - the red-and-white hue of the brief.

  sky          a physical multiple-scattering sky with the sun in it, tinted for a late golden hour
  sun          a sun lamp pointing exactly where the sky's sun is
  cloud deck   the sea of cloud the film opens above and dives through
  wisps        broken cloud just under the deck, for parallax on the way down
  towers       cumulonimbus anvils around the horizon
  cirrus       high streaks painted on sheets far above
  plume        the ash column from the crater, rising, mushrooming into the deck, lit from below by the magma
  lightning    branching bolts inside the plume (volcanic lightning), each with its own flash
  haze         aerial perspective and god rays
  ash fall     flakes and cinders drifting past the camera, anchored in the world (real parallax)
"""
import math
import numpy as np
import bpy

import kit
from kit import T, END, clamp, smoothstep, bell, hash01, rng, log
import terrain

# ============================================================================================ the sun
SUN_AZIMUTH = math.radians(128.0)       # where the opening shot looks, over the clouds
SUN_ELEVATION = math.radians(7.5)       # low: long golden light under the deck
SUN_DIR = np.array([math.cos(SUN_ELEVATION) * math.cos(SUN_AZIMUTH),
                    math.cos(SUN_ELEVATION) * math.sin(SUN_AZIMUTH),
                    math.sin(SUN_ELEVATION)])

DECK_Z = (138.0, 206.0)                 # the cloud deck's base and top
DECK_SIZE = 1700.0


def build_world():
    w = bpy.data.worlds.new('Sky')
    bpy.context.scene.world = w
    w.use_nodes = True
    g = kit.Graph(w.node_tree)
    out = g.node('ShaderNodeOutputWorld')
    bg = g.node('ShaderNodeBackground')
    try:
        sky = g.node('ShaderNodeTexSky')
        for st in ('MULTIPLE_SCATTERING', 'NISHITA', 'SINGLE_SCATTERING'):
            try:
                sky.sky_type = st
                break
            except Exception:
                continue
        sky.sun_elevation = SUN_ELEVATION
        sky.sun_rotation = SUN_AZIMUTH - math.pi / 2
        for a, v in (('sun_disc', True), ('sun_size', math.radians(2.2)), ('sun_intensity', 0.55), ('altitude', 1200.0),
                     ('air_density', 1.4), ('dust_density', 5.5), ('aerosol_density', 5.5), ('ozone_density', 1.2)):
            if hasattr(sky, a):
                try:
                    setattr(sky, a, v)
                except Exception:
                    pass
        # golden-hour grade on the sky itself: warmer near the horizon, a touch of rose overhead
        coords = g.coords('Generated')
        x, y, z = g.sep(g.vmath('NORMALIZE', coords))
        horizon = g.maprange(z, 0.0, 0.35, 1.0, 0.0)
        tint = g.mix(horizon, (0.95, 0.78, 0.86), (1.0, 0.62, 0.42))
        col = g.mix(1.0, g.out(sky, 'Color'), tint, blend='MULTIPLY')
        g.feed(bg.inputs['Color'], col)
        g.feed(bg.inputs['Strength'], 0.16)
    except Exception:
        kit.log_exc('sky texture')
        g.feed(bg.inputs['Color'], (0.55, 0.3, 0.22))
        g.feed(bg.inputs['Strength'], 0.6)
    g.feed(out.inputs['Surface'], bg)
    return w


def build_sun():
    sun = kit.light('Sun', 'SUN', 4.5, (1.0, 0.6, 0.35), math.radians(1.2))
    d = -SUN_DIR
    sun.rotation_euler = kit.look_at((0, 0, 0), d).to_euler()
    sky_fill = kit.light('SkyFill', 'SUN', 0.35, (0.55, 0.62, 1.0), math.radians(40), shadow=False)
    sky_fill.rotation_euler = (math.radians(20), 0, math.radians(-120))
    return sun, sky_fill


# ============================================================================================ clouds
def cloud_material(name, dims, coverage=0.62, density=0.07, cell=85.0, base_soft=0.08, top_round=0.55,
                   erosion=0.32, wind=(1.4, 0.6), red_glow=1.0, profile='cumulus', seed=0.0):
    """A volume material for a box of size dims (world units). Density as described at the top of this file."""
    m, g = kit.material(name)
    co = g.coords('Object')
    t = g.uniform(lambda f: f / kit.FPS, 'time')
    P = g.vmath('MULTIPLY', co, dims)
    drift = g.comb(g.mul(t, wind[0]), g.mul(t, wind[1]), g.mul(t, 0.15))
    Pw = g.vmath('ADD', g.vmath('ADD', P, drift), (seed * 731.0, seed * 377.0, 0.0))
    x, y, z = g.sep(co)
    hz = g.add(z, 0.5)
    # the height profile: a flat dark base, then rounded tops
    if profile == 'tower':
        prof = g.mul(g.maprange(hz, 0.0, base_soft, 0.0, 1.0), g.maprange(hz, 0.55, 1.0, 1.0, 0.25))
    elif profile == 'wisp':
        prof = g.mul(g.maprange(hz, 0.0, 0.35, 0.0, 1.0), g.maprange(hz, 0.5, 1.0, 1.0, 0.0))
    else:
        prof = g.mul(g.maprange(hz, 0.0, base_soft, 0.0, 1.0), g.maprange(hz, top_round * 0.5, 1.0, 1.0, 0.0))
    # coverage varies over the sky: banks, gaps, lone towers
    cov_n = g.noise(Pw, scale=1.0 / 700.0, detail=2, rough=0.5)
    if profile == 'tower':
        wall = g.maprange(g.vmath('LENGTH', g.comb(x, y, 0.0)), 0.12, 0.47, 1.0, 0.0)
    else:
        wall = g.maprange(g.math('MAXIMUM', g.math('ABSOLUTE', x), g.math('ABSOLUTE', y)), 0.3, 0.49, 1.0, 0.0)
    cov = g.mul(g.mul(g.maprange(cov_n, 0.35, 0.65, coverage * 0.55, min(0.95, coverage * 1.35)), prof), wall)
    # billowy base shape
    cells = g.voronoi(Pw, scale=1.0 / cell, feature='F1', out='Distance')
    cells2 = g.voronoi(Pw, scale=2.3 / cell, feature='F1', out='Distance')
    bill = g.sub(1.0, g.add(g.mul(cells, 0.65), g.mul(cells2, 0.35)))
    fb = g.noise(Pw, scale=1.6 / cell, detail=5, rough=0.55)
    shape = g.add(g.mul(bill, 0.62), g.mul(fb, 0.48))
    thresh = g.sub(1.02, cov)
    base = g.maprange(shape, thresh, g.add(thresh, 0.22), 0.0, 1.0)
    # erosion: fine noise eats the edges into wisps, more strongly at the bottom
    fine = g.noise(Pw, scale=7.0 / cell, detail=8, rough=0.62, distortion=0.4)
    ero = g.mul(g.mul(fine, erosion), g.maprange(hz, 0.0, 0.6, 1.4, 0.7))
    dens = g.math('MAXIMUM', g.sub(base, g.mul(ero, g.sub(1.2, base))), 0.0)
    dens = g.mul(g.mul(dens, g.maprange(wall, 0.0, 0.15, 0.0, 1.0)), density)
    # colour: white, a whisper of rose; the underside glows red near the volcano
    wx, wy, wz = g.sep(P)
    dist = g.vmath('LENGTH', g.comb(g.add(wx, g.uniform(lambda f: 0.0, 'cx')), wy, 0.0))
    near = g.maprange(dist, 120.0, 520.0, 1.0, 0.0)
    under = g.maprange(hz, 0.0, 0.45, 1.0, 0.0)
    glow = g.mul(g.mul(near, under), red_glow)
    surge = g.uniform(lambda f: 1.0 + 2.2 * float(bell(f, T['erupt'] + 10, 35)) + 0.6 * float(smoothstep(T['erupt'], T['sky'], f)), 'surge')
    em_strength = g.mul(g.mul(dens, g.mul(glow, surge)), 14.0)
    amb = g.mul(dens, 0.45)
    vol = g.node('ShaderNodeVolumePrincipled', Color=(0.97, 0.9, 0.9), Density=dens, Anisotropy=0.42,
                 **{'Absorption Color': (0.02, 0.02, 0.025)})
    emc = g.mix(g.math('MINIMUM', g.mul(glow, 3.0), 1.0), (0.62, 0.55, 0.62), (1.0, 0.22, 0.06))
    g.feed(g._find(vol.inputs, 'Emission Color'), emc)
    g.feed(g._find(vol.inputs, 'Emission Strength'), g.add(em_strength, amb))
    g.volume(vol)
    return m


def build_clouds():
    objs = []
    zc = 0.5 * (DECK_Z[0] + DECK_Z[1])
    deck_dims = (DECK_SIZE, DECK_SIZE, DECK_Z[1] - DECK_Z[0])
    objs.append(kit.box('CloudDeck', (0, 0, zc), deck_dims,
                        cloud_material('CloudDeck', deck_dims, coverage=0.66, density=0.11, cell=90.0, seed=0.1)))
    wisp_dims = (900.0, 900.0, 26.0)
    objs.append(kit.box('CloudWisps', (0, -60, DECK_Z[0] - 22), wisp_dims,
                        cloud_material('CloudWisps', wisp_dims, coverage=0.34, density=0.05, cell=40.0,
                                       erosion=0.45, profile='wisp', seed=0.4)))
    # towering cumulonimbus around the horizon, placed so the sun backlights some of them
    g = rng('towers')
    for k in range(9):
        az = SUN_AZIMUTH + g.uniform(-1.3, 1.3) if k < 5 else g.uniform(0, 2 * np.pi)
        dist = g.uniform(1000, 1500)
        hgt = g.uniform(260, 420)
        wid = g.uniform(220, 380)
        cx, cy = dist * math.cos(az), dist * math.sin(az)
        dims = (wid, wid, hgt)
        objs.append(kit.box(f'Tower{k}', (cx, cy, DECK_Z[0] - 30 + hgt * 0.5), dims,
                            cloud_material(f'Tower{k}', dims, coverage=0.78, density=0.06, cell=70.0, base_soft=0.05,
                                           profile='tower', red_glow=0.0, seed=1.0 + k)))
    log(f'atmosphere: {len(objs)} cloud volumes')
    return objs


def cirrus_material():
    m, g = kit.material('Cirrus', blended=True)
    co = g.coords('Object')
    t = g.uniform(lambda f: f / kit.FPS, 'time')
    p = g.mapping(g.vmath('ADD', co, g.comb(g.mul(t, 0.002), 0.0, 0.0)), scale=(1.0, 6.0, 1.0))
    streak = g.noise(p, scale=3.0, detail=6, rough=0.55, distortion=0.6)
    fine = g.noise(co, scale=40.0, detail=3)
    a = g.mul(g.maprange(streak, 0.5, 0.72, 0.0, 0.55), g.maprange(fine, 0.3, 0.7, 0.6, 1.0))
    x, y, z = g.sep(co)
    edge = g.mul(g.maprange(g.math('ABSOLUTE', x), 0.35, 0.5, 1.0, 0.0), g.maprange(g.math('ABSOLUTE', y), 0.35, 0.5, 1.0, 0.0))
    g.surface(g.over(g.mul(a, edge), g.emission((1.0, 0.72, 0.62), 0.9)))
    return m


def build_cirrus():
    mat = cirrus_material()
    s = 6000.0
    slot = kit.MeshSlot('Cirrus', [mat], smooth=False, shadow=False)
    V = np.array([[-s, -s, 900], [s, -s, 900], [s, s, 900], [-s, s, 900]], dtype=np.float64)
    slot.set(V, [(0, 1, 2, 3)])
    slot.ob.rotation_euler = (0, 0, SUN_AZIMUTH)
    return slot


# ============================================================================================ the plume
PLUME_C = (0.0, 0.0, 150.0)
PLUME_DIMS = (200.0, 200.0, 250.0)


def plume_power(f):
    """How hard the volcano is venting: restless before, enormous at the eruption, a heavy column after."""
    pre = 0.55 + 0.25 * float(smoothstep(T['push'], T['erupt'], f))
    burst = 1.3 * float(bell(f, T['erupt'] + 20, 40))
    after = 0.35 * float(smoothstep(T['erupt'], T['circle'], f))
    settle = 1.0 - 0.45 * float(smoothstep(T['back'], T['rise'] + 30, f))
    return (pre + burst + after) * settle


def plume_material():
    m, g = kit.material('Plume')
    co = g.coords('Object')
    t = g.uniform(lambda f: f / kit.FPS, 'time')
    P = g.vmath('MULTIPLY', co, PLUME_DIMS)
    x, y, z = g.sep(P)
    zw = g.add(z, PLUME_C[2])                                   # world height
    # domain warp + rising scroll: the column boils upward
    rise = g.comb(0.0, 0.0, g.mul(t, -7.5))
    warp_n = g.noise(g.vmath('ADD', P, rise), scale=0.012, detail=3, rough=0.5, out='Color')
    warp = g.vmath('SCALE', g.vmath('SUBTRACT', warp_n, (0.5, 0.5, 0.5)), scale=38.0)
    Q = g.vmath('ADD', g.vmath('ADD', P, rise), warp)
    billow = g.noise(Q, scale=0.03, detail=7, rough=0.58, distortion=0.3)
    cellv = g.voronoi(Q, scale=0.022, feature='F1', out='Distance')
    shape = g.add(g.mul(billow, 0.65), g.mul(g.sub(1.0, cellv), 0.45))
    # the column: narrow at the vent, widening, then a cap that spreads under the deck
    radial = g.vmath('LENGTH', g.comb(x, y, 0.0))
    power = g.uniform(plume_power, 'power')
    width = g.add(g.mul(g.sub(zw, terrain.CRATER_FLOOR), 0.32), 7.0)
    cap = g.maprange(zw, DECK_Z[0] - 40, DECK_Z[0] + 10, 0.0, 1.0)
    width = g.add(width, g.mul(cap, 55.0))
    width = g.mul(width, g.add(0.7, g.mul(power, 0.3)))
    inside = g.maprange(g.math('DIVIDE', radial, width), 1.05, 0.35, 0.0, 1.0)
    base = g.maprange(zw, terrain.CRATER_FLOOR, terrain.CRATER_FLOOR + 8, 0.0, 1.0)
    top = g.maprange(zw, DECK_Z[1] + 40, DECK_Z[1] + 110, 1.0, 0.0)
    dens = g.mul(g.mul(g.mul(inside, base), top), g.maprange(shape, 0.42, 0.72, 0.0, 1.0))
    dens = g.mul(dens, g.mul(power, 0.16))
    # magma light from below, and the flash of lightning inside
    glow_h = g.maprange(zw, terrain.CRATER_FLOOR, terrain.CRATER_FLOOR + 45, 1.0, 0.0)
    calm = g.uniform(lambda f: 1.0 - 0.7 * float(smoothstep(T['back'], T['rise'] + 20, f)), 'calm')
    glow = g.mul(g.mul(g.mul(glow_h, glow_h), g.mul(power, 9.0)), calm)
    flash = g.uniform(lambda f: LIGHTNING.flash(f), 'flash')
    fpos = g.uniform3(lambda f: LIGHTNING.flash_pos(f), 'flash_pos')
    fd = g.vmath('DISTANCE', g.comb(x, y, zw), fpos)
    fl = g.mul(g.maprange(fd, 0.0, 60.0, 1.0, 0.0), g.mul(flash, 7.0))
    em = g.mul(dens, g.add(glow, fl))
    emc = g.mix(g.math('MINIMUM', g.mul(fl, 0.2), 1.0), (1.0, 0.27, 0.05), (0.72, 0.78, 1.0))
    vol = g.node('ShaderNodeVolumePrincipled', Color=(0.09, 0.08, 0.075), Density=dens, Anisotropy=0.15,
                 **{'Absorption Color': (0.05, 0.045, 0.04)})
    g.feed(g._find(vol.inputs, 'Emission Color'), emc)
    g.feed(g._find(vol.inputs, 'Emission Strength'), em)
    g.volume(vol)
    return m


# ============================================================================================ volcanic lightning
class Lightning:
    """Bolts inside the plume. Each strike: a jagged main channel, two or three forks, on-off-on flicker."""
    STRIKES = [(196, 0), (231, 1), (279, 2), (318, 3), (349, 4), (391, 5), (452, 6), (688, 7), (741, 8), (776, 9)]

    def __init__(self):
        self.bolts = {}
        for f0, k in self.STRIKES:
            self.bolts[k] = self._bolt(k)
        m, g = kit.material('Bolt', blended=True)
        x = g.attr('glow')
        u = g.out(g.node('ShaderNodeUVMap'), 'UV')
        ux, uy, uz = g.sep(u)
        core = g.maprange(g.math('ABSOLUTE', g.sub(uy, 0.5)), 0.0, 0.5, 1.0, 0.0)
        g.surface(g.additive((0.78, 0.82, 1.0), g.mul(g.mul(core, core), g.mul(x, 60.0))))
        self.mat = m
        self.slot = kit.MeshSlot('Lightning', [m], smooth=False, shadow=False)
        self.light = kit.light('BoltFlash', 'POINT', 0, (0.7, 0.76, 1.0), 25.0, (0, 0, 120), shadow=False)
        self.current = None

    def _bolt(self, k):
        g = rng('bolt', k)
        top = np.array([g.normal(0, 14), g.normal(0, 14), g.uniform(110, 190)])
        bot = top + np.array([g.normal(0, 30), g.normal(0, 30), -g.uniform(40, 85)])
        main = self._jagged(top, bot, g, 6)
        forks = []
        for _ in range(g.integers(2, 4)):
            i = g.integers(len(main) // 4, len(main) * 3 // 4)
            d = np.array([g.normal(0, 1), g.normal(0, 1), -g.uniform(0.3, 1.0)])
            d /= np.linalg.norm(d)
            forks.append(self._jagged(main[i], main[i] + d * g.uniform(15, 35), g, 4))
        return main, forks

    @staticmethod
    def _jagged(a, b, g, depth):
        pts = [a, b]
        disp = np.linalg.norm(b - a) * 0.22
        for _ in range(depth):
            new = [pts[0]]
            for p, q in zip(pts[:-1], pts[1:]):
                mid = (p + q) / 2 + g.normal(0, disp, 3)
                new += [mid, q]
            pts = new
            disp *= 0.55
        return np.array(pts)

    def strike_at(self, f):
        for f0, k in self.STRIKES:
            if f0 <= f < f0 + 7:
                return f0, k
        return None

    def flash(self, f):
        s = self.strike_at(f)
        if not s:
            return 0.0
        age = f - s[0]
        return [1.0, 0.35, 0.0, 0.9, 0.6, 0.25, 0.08][min(int(age), 6)]

    def flash_pos(self, f):
        s = self.strike_at(f)
        if not s:
            return (0.0, 0.0, -999.0)
        main, _ = self.bolts[s[1]]
        return tuple(main[len(main) // 2])

    def update(self, ctx):
        s = self.strike_at(ctx.f)
        fl = self.flash(ctx.f)
        if not s or fl <= 0.01:
            self.slot.clear()
            self.light.data.energy = 0
            return
        main, forks = self.bolts[s[1]]
        P0, P1, Wd, G = [], [], [], []
        for line, w, gl in [(main, 0.7, 1.0)] + [(fk, 0.4, 0.7) for fk in forks]:
            P0.append(line[:-1])
            P1.append(line[1:])
            Wd.append(np.full(len(line) - 1, w))
            G.append(np.full(len(line) - 1, gl * fl))
        V, F, UV = kit.streaks(np.vstack(P0), np.vstack(P1), np.concatenate(Wd), ctx.cam_pos)
        self.slot.set(V, F, uv=UV, attrs={'glow': np.repeat(np.concatenate(G), 4)})
        self.light.location = tuple(main[len(main) // 2])
        self.light.data.energy = 4.0e5 * fl


LIGHTNING = None


# ============================================================================================ haze, god rays
def haze_material():
    m, g = kit.material('Haze')
    co = g.coords('Object')
    x, y, z = g.sep(co)
    zw = g.mul(g.add(z, 0.5), 700.0)
    falloff = g.math('EXPONENT', g.mul(zw, -1.0 / 85.0))
    near_volcano = g.maprange(g.vmath('LENGTH', g.comb(g.mul(x, 5000.0), g.mul(y, 5000.0), 0.0)), 150.0, 900.0, 1.6, 1.0)
    dens = g.mul(g.mul(falloff, 0.0007), near_volcano)
    vol = g.node('ShaderNodeVolumePrincipled', Color=(0.92, 0.86, 0.84), Density=dens, Anisotropy=0.5,
                 **{'Absorption Color': (0.2, 0.12, 0.1)})
    g.volume(vol)
    return m


def build_haze():
    return kit.box('Haze', (0, 0, 349.0), (5000.0, 5000.0, 700.0), haze_material())


# ============================================================================================ ash fall around the camera
class AshFall:
    """Flakes of ash and a few glowing cinders drifting down, wrapped in a box that travels with the camera but
    anchored in the world - when the camera moves they slide past at their true parallax."""
    N = 900
    BOX = 46.0

    def __init__(self):
        k = np.arange(self.N)
        self.base = np.stack([hash01(k, 1), hash01(k, 2), hash01(k, 3)], 1) * self.BOX
        self.size = 0.03 + 0.09 * hash01(k, 4) ** 2
        self.ember = hash01(k, 5) > 0.9
        self.phase = hash01(k, 6) * 6.28
        self.fall = 0.025 + 0.03 * hash01(k, 7)
        ma, ga = kit.material('Ash', blended=True)
        uv = ga.out(ga.node('ShaderNodeUVMap'), 'UV')
        ux, uy, uz = ga.sep(uv)
        d = ga.vmath('LENGTH', ga.comb(ga.sub(ux, 0.5), ga.sub(uy, 0.5), 0.0))
        soft = ga.maprange(d, 0.5, 0.15, 0.0, 1.0)
        hot = ga.attr('hot')
        fade = ga.attr('fade')
        flake = ga.node('ShaderNodeBsdfDiffuse', Color=(0.07, 0.065, 0.06))
        glow = ga.emission((1.0, 0.42, 0.08), ga.mul(hot, 18.0))
        ad = ga.node('ShaderNodeAddShader')
        ga.feed(ad.inputs[0], flake)
        ga.feed(ad.inputs[1], glow)
        ga.surface(ga.over(ga.mul(soft, fade), ad.outputs[0]))
        self.slot = kit.MeshSlot('AshFall', [ma], smooth=False, shadow=False)

    def amount(self, f):
        return float(smoothstep(T['under'], T['under'] + 40, f) * (1 - smoothstep(T['sky'] - 20, T['sky'] + 10, f))
                     + 0.6 * smoothstep(T['base'] - 10, T['base'] + 20, f))

    def update(self, ctx):
        amt = self.amount(ctx.f)
        if amt < 0.02:
            self.slot.clear()
            return
        t = ctx.f
        wind = np.array([0.03, 0.012, 0.0]) * t
        drop = np.stack([np.zeros(self.N), np.zeros(self.N), -self.fall * t], 1)
        sway = np.stack([np.sin(t * 0.05 + self.phase) * 0.6, np.cos(t * 0.04 + self.phase) * 0.6, np.zeros(self.N)], 1)
        P = self.base + wind + drop + sway
        rel = np.mod(P - ctx.cam_pos, self.BOX) - self.BOX / 2
        P = ctx.cam_pos + rel
        d = np.linalg.norm(rel, axis=1)
        keep = (d > 1.2) & (hash01(np.arange(self.N), 9) < amt)
        P = P[keep]
        size = self.size[keep] * np.where(self.ember[keep], 1.6, 1.0)
        V, F, UV = kit.billboards(P, size, ctx.cam_right, ctx.cam_up, rot=self.phase[keep])
        fade = np.repeat(clamp(1.0 - (d[keep] / (self.BOX * 0.5)) ** 2) * 0.9, 4)
        hot = np.repeat(self.ember[keep].astype(float) * (0.6 + 0.4 * np.sin(t * 0.3 + self.phase[keep])), 4)
        self.slot.set(V, F, uv=UV, attrs={'fade': fade, 'hot': hot})


# ============================================================================================ lens flare from the sun
class LensFlare:
    """A real lens flare: when the sun is in front of the lens, a bright core sits on it, and ghosts (discs, rings
    and a hexagon - reflections between lens elements) line up on the axis through the frame centre, on the other
    side. Built in camera space every frame from the sun's actual screen position."""
    GHOSTS = [  # (position along the axis: 1 = sun, 0 = centre, -1 = mirrored; size; colour; kind)
        (1.0, 0.34, (1.0, 0.78, 0.5), 'core'),
        (1.0, 0.9, (1.0, 0.5, 0.25), 'halo'),
        (0.55, 0.05, (1.0, 0.6, 0.3), 'disc'),
        (0.25, 0.09, (0.6, 1.0, 0.5), 'ring'),
        (-0.18, 0.07, (1.0, 0.45, 0.25), 'hex'),
        (-0.42, 0.13, (0.5, 0.7, 1.0), 'ring'),
        (-0.7, 0.05, (1.0, 0.8, 0.4), 'disc'),
        (-1.05, 0.2, (1.0, 0.4, 0.3), 'hex'),
    ]
    KIND = {'core': 0.0, 'halo': 1.0, 'disc': 2.0, 'ring': 3.0, 'hex': 4.0}

    def __init__(self):
        m, g = kit.material('Flare', blended=True)
        uv = g.out(g.node('ShaderNodeUVMap'), 'UV')
        ux, uy, uz = g.sep(uv)
        cx, cy = g.sub(ux, 0.5), g.sub(uy, 0.5)
        d = g.mul(g.vmath('LENGTH', g.comb(cx, cy, 0.0)), 2.0)
        kind = g.attr('kind')
        gain = g.attr('gain')
        col = g.attr('col', out='Vector')
        core = g.math('POWER', g.maprange(d, 1.0, 0.0, 0.0, 1.0), 3.0)
        halo = g.math('POWER', g.maprange(d, 1.0, 0.0, 0.0, 1.0), 1.6)
        disc = g.maprange(d, 1.0, 0.8, 0.0, 0.35)
        ring = g.mul(g.maprange(d, 1.0, 0.92, 0.0, 1.0), g.maprange(d, 0.75, 0.9, 0.0, 1.0))
        ang = g.math('ARCTAN2', cy, cx)
        hexd = g.math('DIVIDE', d, g.math('COSINE', g.sub(g.math('MODULO', g.add(ang, 3.1416), 1.0472), 0.5236)))
        hexv = g.maprange(hexd, 0.92, 0.82, 0.0, 0.3)
        sel = lambda k: g.maprange(g.math('ABSOLUTE', g.sub(kind, k)), 0.5, 0.0, 0.0, 1.0)
        shape = g.add(g.add(g.mul(core, sel(0.0)), g.mul(g.mul(halo, 0.25), sel(1.0))),
                      g.add(g.add(g.mul(disc, sel(2.0)), g.mul(g.mul(ring, 0.4), sel(3.0))), g.mul(hexv, sel(4.0))))
        g.surface(g.additive(col, g.mul(shape, g.mul(gain, 6.0))))
        self.slot = kit.MeshSlot('LensFlare', [m], smooth=False, shadow=False)

    def visibility(self, f):
        """How much of the sun reaches the lens: clear above the deck, gone inside it, a glow under it."""
        above = 1.0 - float(smoothstep(T['tilt'] + 10, T['dive'], f))
        sky = float(smoothstep(T['sky'] - 8, T['sky'] + 12, f) * (1 - smoothstep(T['sky_end'], T['base'], f)))
        return max(above, 0.75 * sky)

    def update(self, ctx):
        vis = self.visibility(ctx.f)
        d = SUN_DIR
        facing = float(np.dot(d, ctx.cam_fwd))
        if vis < 0.02 or facing < 0.2:
            self.slot.clear()
            return
        z = 10.0                                         # the flare lives on a plane 10 units in front of the lens
        half_h = z * 12.0 / ctx.lens
        half_w = half_h * kit.W / kit.H
        sx = float(np.dot(d, ctx.cam_right)) / facing * z
        sy = float(np.dot(d, ctx.cam_up)) / facing * z
        if abs(sx) > half_w * 1.6 or abs(sy) > half_h * 1.6:
            self.slot.clear()
            return
        centre = ctx.cam_pos + ctx.cam_fwd * z
        edge = 1.0 - float(smoothstep(0.6, 1.0, max(abs(sx) / half_w, abs(sy) / half_h)))
        C, S, K, G, COL = [], [], [], [], []
        for pos, size, col, kind in self.GHOSTS:
            p = centre + ctx.cam_right * sx * pos + ctx.cam_up * sy * pos
            C.append(p)
            S.append(size * half_h * 2)
            K.append(self.KIND[kind])
            G.append(vis * (0.6 + 0.4 * edge) * (0.7 if kind in ('core', 'halo') else 0.1 * edge))
            COL.append(col)
        V, F, UV = kit.billboards(np.array(C), np.array(S), ctx.cam_right, ctx.cam_up)
        self.slot.set(V, F, uv=UV, attrs={'kind': np.repeat(K, 4), 'gain': np.repeat(G, 4),
                                           'col': np.repeat(np.array(COL), 4, axis=0)})


# ============================================================================================ virga under the towers
def virga_material(k):
    """Rain that never reaches the ground: soft vertical streaks hanging under a storm tower."""
    m, g = kit.material(f'Virga{k}')
    co = g.coords('Object')
    t = g.uniform(lambda f: f / kit.FPS, 'time')
    x, y, z = g.sep(co)
    streak = g.noise(g.mapping(g.vmath('ADD', co, g.comb(0.0, 0.0, g.mul(t, 0.02))), scale=(6.0, 6.0, 0.4)), scale=4.0, detail=4)
    hang = g.maprange(z, -0.5, 0.5, 0.0, 1.0)
    radial = g.vmath('LENGTH', g.comb(x, y, 0.0))
    dens = g.mul(g.mul(g.maprange(streak, 0.45, 0.7, 0.0, 1.0), g.mul(hang, hang)), g.maprange(radial, 0.5, 0.2, 0.0, 1.0))
    vol = g.node('ShaderNodeVolumePrincipled', Color=(0.55, 0.5, 0.55), Density=g.mul(dens, 0.012), Anisotropy=0.3)
    g.volume(vol)
    return m


def build_virga(clouds):
    out = []
    for k, ob in enumerate([c for c in clouds if c.name.startswith('Tower')][:5]):
        w = ob.scale.x * 0.7
        h = DECK_Z[0] - 30
        out.append(kit.box(f'Virga{k}', (ob.location.x, ob.location.y, h * 0.5), (w, w, h), virga_material(k)))
    return out


# ============================================================================================ a flock over the clouds
class Birds:
    """A loose flock crossing the opening shot, tiny against the clouds: the sky gets its scale and its life."""
    N = 26

    def __init__(self):
        g = rng('birds')
        self.off = np.stack([g.normal(0, 7, self.N), g.normal(0, 4, self.N), g.normal(0, 2.5, self.N)], 1)
        self.phase = g.uniform(0, 6.28, self.N)
        self.rate = g.uniform(0.38, 0.5, self.N)
        m, gg = kit.material('Bird')
        gg.surface(gg.node('ShaderNodeBsdfDiffuse', Color=(0.02, 0.018, 0.02)))
        self.slot = kit.MeshSlot('Birds', [m], smooth=False, shadow=False)

    def centre(self, f):
        a = np.array([70.0, -190.0, 224.0])
        b = np.array([250.0, -300.0, 233.0])
        u = (f - T['open']) / (T['dive'] - T['open'])
        return a + (b - a) * u

    def update(self, ctx):
        if ctx.f > T['dive'] + 5:
            self.slot.clear()
            return
        c = self.centre(ctx.f)
        heading = kit.norm(np.array([180.0, -110.0, 9.0]))
        side = kit.norm(np.cross(heading, [0, 0, 1.0]))
        V, F = [], []
        for i in range(self.N):
            p = c + self.off[i] + np.array([0, 0, math.sin(ctx.f * 0.05 + self.phase[i]) * 0.6])
            flap = math.sin(ctx.f * self.rate[i] + self.phase[i])
            span = 0.9
            tipz = flap * 0.45
            body = p + heading * 0.35
            l = p + side * span + np.array([0, 0, tipz]) - heading * 0.2
            r = p - side * span + np.array([0, 0, tipz]) - heading * 0.2
            tail = p - heading * 0.4
            b = len(V)
            V += [body, l, tail, r]
            F += [(b, b + 1, b + 2), (b, b + 2, b + 3)]
        self.slot.set(np.array(V), F)


# ============================================================================================ for the director
def toward_sun(p, dist=400.0, lift=0.0):
    """A point in the direction of the sun from p: where to look when the camera turns up to the sun."""
    p = np.asarray(p, dtype=np.float64)
    return p + SUN_DIR * dist + np.array([0.0, 0.0, lift])


def sun_on_screen(ctx):
    """(x, y) of the sun in frame units (-1..1 on each axis), or None when it is behind the camera."""
    facing = float(np.dot(SUN_DIR, ctx.cam_fwd))
    if facing <= 0.05:
        return None
    half_h = 12.0 / ctx.lens
    half_w = half_h * kit.W / kit.H
    return (float(np.dot(SUN_DIR, ctx.cam_right)) / facing / half_w,
            float(np.dot(SUN_DIR, ctx.cam_up)) / facing / half_h)


# ============================================================================================ build + per-frame update
class Atmosphere:
    def __init__(self):
        global LIGHTNING
        self.world = build_world()
        self.sun, self.fill = build_sun()
        LIGHTNING = Lightning()
        self.lightning = LIGHTNING
        self.clouds = build_clouds()
        self.cirrus = build_cirrus()
        self.plume = kit.box('Plume', PLUME_C, PLUME_DIMS, plume_material())
        self.haze = build_haze()
        self.ash = AshFall()
        self.flare = LensFlare()
        self.virga = build_virga(self.clouds)
        self.birds = Birds()
        log('atmosphere: sky, sun, clouds, plume, lightning, haze, ash, flare, virga, birds')

    def update(self, ctx):
        f = ctx.f
        # the sun dims a little as the ash column thickens over the eruption
        dim = 1.0 - 0.25 * float(smoothstep(T['erupt'], T['circle'], f)) * (1 - float(smoothstep(T['sky'] - 30, T['sky'], f)))
        self.sun.data.energy = 4.5 * dim
        self.lightning.update(ctx)
        self.ash.update(ctx)
        self.flare.update(ctx)
        self.birds.update(ctx)


def build():
    at = Atmosphere()
    kit.register(30, 'atmosphere', at.update)
    return at
