"""
director.py - builds the film and directs it: the camera, the product reveal, the words, the render.

Run it inside Blender:
    blender --python film/director.py                       open the app with the whole film built (look around)
    blender -b --python film/director.py -- stills 1,372,566 50     render a few frames (50% size) to out/stills
    blender -b --python film/director.py -- range 1 48              render frames 1..48 to out/frames (resumable)

The camera is one continuous move from the first frame to the last, written as keys: where the camera is, what it
looks at, and through which lens. Between keys the position flows on a centripetal Catmull-Rom curve (no kinks, no
overshoot); a key's target may be a moving thing (the dragon's head, the sun, the rising jhumka) and is re-evaluated
every frame, so the camera follows it. On top: a hand-held breath that never stops, the ground's rumble before and
during the eruption, a buffet as the dragon tears past, a lens that breathes, and focus that racks to what matters.
"""
import os
import sys
import math
import time
import importlib
import numpy as np
import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
os.environ.setdefault('FILM_ROOT', os.path.dirname(HERE))

import kit
import terrain
import atmosphere
import dragon
import fire
for _m in (kit, terrain, atmosphere, dragon, fire):
    importlib.reload(_m)
from kit import T, END, FPS, clamp, smoothstep, bell, lerp, log, norm, v3

# ============================================================================================ where things are
A = terrain.A
C = terrain.C
SUN = atmosphere.SUN_DIR


def ground(x, y, lift):
    return np.array([x, y, float(terrain.height(x, y)) + lift])


def flank(s, lift):
    """A point on the line from C (s = 0) up to A (s = 1), riding `lift` above the actual slope."""
    p = C + (A - C) * s
    return ground(p[0], p[1], lift)


def dragon_head(f):
    return dragon.head_pos(f) + dragon.FLIGHT.velocity(f) * 3.0


def dragon_or_sun(f):
    """Follows the dragon away, then lets it go and settles on the sun."""
    w = float(smoothstep(T['sky'] + 8, T['sky_end'] - 4, f))
    cam = camera_pos(f)
    toward = atmosphere.toward_sun(cam, 420.0, -12.0)
    return dragon_head(f) * (1 - w) + toward * w


def sun_from(p, lift=-20.0):
    return lambda f: atmosphere.toward_sun(p, 520.0, lift)


# ============================================================================================ the shot list
# (frame, camera position, look-at (point or f -> point), lens mm, roll degrees)
CLOUD_TOP = atmosphere.DECK_Z[1]
P_OPEN = np.array([22.0, -64.0, CLOUD_TOP + 9])
JH_BASE = terrain.PEAK + 18.0                # where the jhumka settles (centre height), clear above the rim

SHOTS = [
    (1,   P_OPEN, P_OPEN + np.array([310.0, -395.0, -42.0]), 24, 0.0),        # above a sea of cloud, the sun behind us
    (44,  P_OPEN + np.array([8.0, -10.0, -2.0]), P_OPEN + np.array([330.0, -360.0, -60.0]), 24, -1.5),
    (T['tilt'], np.array([30.0, -78.0, CLOUD_TOP + 3]), np.array([90.0, -150.0, 120.0]), 22, -3.0),   # nosing down
    (T['dive'], np.array([20.0, -70.0, 176.0]), np.array([10.0, -40.0, 60.0]), 22, -1.0),       # into the cloud
    (140, np.array([1.0, -64.0, 148.0]), np.array([0.0, 0.0, 38.0]), 22, 0.0),
    (T['under'], np.array([-6.0, -92.0, 116.0]), np.array([0.0, 0.0, 34.0]), 24, 1.0),        # the volcano below
    (210, np.array([-46.0, -114.0, 80.0]), np.array([0.0, 0.0, 30.0]), 26, 1.5),
    (T['profile'], np.array([-98.0, -110.0, 44.0]), np.array([0.0, 0.0, 30.0]), 30, 0.5),     # in profile
    (280, np.array([-88.0, -98.0, 39.0]), np.array([0.0, 0.0, 34.0]), 30, 0.0),
    (T['push'], np.array([-72.0, -88.0, 37.0]), np.array([0.0, 0.0, 38.0]), 32, 0.0),         # pushing in
    (350, np.array([-60.0, -81.0, 37.0]), np.array([0.0, 0.0, 41.0]), 32, -0.5),
    (T['erupt'], np.array([-56.0, -79.0, 38.0]), np.array([0.0, 0.0, 48.0]), 28, 0.0),        # it bursts
    (T['climb'], np.array([-53.0, -79.0, 40.0]), dragon_head, 26, 1.0),
    (T['circle'], np.array([-47.0, -82.0, 42.0]), dragon_head, 26, 1.5),
    (480, np.array([-41.0, -84.0, 44.0]), dragon_head, 26, 0.5),
    (T['toward'], np.array([-35.0, -80.0, 46.0]), dragon_head, 25, -1.0),
    (545, np.array([-31.0, -76.0, 48.0]), dragon_head, 24, -2.5),
    (T['pass_'], np.array([-28.0, -72.0, 50.0]), dragon_head, 22, -4.0),     # past the lens
    (590, np.array([-27.0, -70.0, 50.0]), dragon_head, 22, -2.0),
    (T['sky'], np.array([-26.5, -69.0, 49.5]), dragon_or_sun, 22, -1.0),     # up, after it: the sun
    (T['sky_end'], np.array([-25.0, -67.0, 48.0]), dragon_or_sun, 24, 0.0),
    (690, np.array([-92.0, 10.0, 30.0]), np.array([0.0, 0.0, 40.0]), 24, 1.5),
    (T['base'], ground(C[0] + 2.0, C[1] - 4.0, 4.5), np.array([0.0, 0.0, 40.0]), 24, 0.5),    # down at C
    (T['flank'], flank(0.08, 8.0), np.array([0.0, 0.0, 46.0]), 22, 0.0),                     # C -> A up the slope
    (760, flank(0.38, 8.0), np.array([0.0, 0.0, 48.0]), 22, -1.0),
    (785, flank(0.72, 8.5), np.array([0.0, 0.0, 49.0]), 22, -1.5),
    (T['rim'], flank(0.9, 10.0), np.array([0.0, 0.0, 34.0]), 22, -1.0),                      # over the rim
    (814, flank(0.97, 15.0), np.array([0.0, 0.0, terrain.CRATER_FLOOR]), 22, 0.0),          # into the mouth
    (821, flank(0.5, 26.0), np.array([0.0, 0.0, JH_BASE - 4]), 30, 0.0),                    # the whip back, high over the slope
    (T['back'], ground(C[0] + 2.0, C[1] - 2.0, 7.0), np.array([0.0, 0.0, JH_BASE - 8]), 40, 0.0),   # pulled back to C
    (T['rise'], ground(C[0] + 1.0, C[1] - 1.5, 7.4), np.array([0.0, 0.0, JH_BASE - 7]), 42, 0.0),
    (T['title'], ground(C[0] - 1.5, C[1] + 0.5, 7.8), np.array([0.0, 0.0, JH_BASE - 5]), 52, 0.0),
    (END, ground(C[0] - 3.0, C[1] + 2.0, 8.0), np.array([0.0, 0.0, JH_BASE - 4.5]), 56, 0.0),
]
_F = np.array([s[0] for s in SHOTS], dtype=np.float64)
_POS = kit.Track([(s[0], s[1]) for s in SHOTS])
_LENS = kit.Track([(s[0], float(s[3])) for s in SHOTS])
_ROLL = kit.Track([(s[0], float(s[4])) for s in SHOTS])


def camera_pos(f):
    return _POS(f)


def _target_value(i, f):
    t = SHOTS[i][2]
    return np.asarray(t(f) if callable(t) else t, dtype=np.float64)


def camera_target(f):
    """Catmull-Rom across the keys' targets, each evaluated NOW - moving targets are followed smoothly."""
    if f <= _F[0]:
        return _target_value(0, f)
    if f >= _F[-1]:
        return _target_value(len(SHOTS) - 1, f)
    i = int(np.searchsorted(_F, f, side='right') - 1)
    u = (f - _F[i]) / (_F[i + 1] - _F[i])
    p1, p2 = _target_value(i, f), _target_value(i + 1, f)
    p0 = _target_value(i - 1, f) if i > 0 else p1 - (p2 - p1)
    p3 = _target_value(i + 2, f) if i + 2 < len(SHOTS) else p2 + (p2 - p1)
    return kit.catmull(p0, p1, p2, p3, u)


# ============================================================================================ the hand on the camera
def shake(f):
    """(yaw, pitch, roll) in radians: breath + ground rumble + the dragon's buffet + the pull-back whip."""
    hand = 0.0022
    yaw = hand * kit.fbm1(f * 0.035, 11, 3)
    pitch = hand * kit.fbm1(f * 0.03, 12, 3)
    roll = hand * 0.6 * kit.fbm1(f * 0.025, 13, 3)
    rum = terrain.rumble(f)
    if rum > 0.001:
        yaw += 0.03 * rum * kit.fbm1(f * 0.85, 21, 3)
        pitch += 0.035 * rum * kit.fbm1(f * 0.9, 22, 3)
        roll += 0.02 * rum * kit.fbm1(f * 0.7, 23, 3)
    buffet = float(bell(f, T['pass_'] + 2, 7))
    yaw += 0.04 * buffet * kit.fbm1(f * 0.6, 31, 2)
    pitch += 0.03 * buffet * kit.fbm1(f * 0.55, 32, 2)
    whip = float(bell(f, (814 + T['back']) / 2, 5))
    roll += 0.03 * whip * kit.fbm1(f * 0.5, 41, 2)
    return yaw, pitch, roll


def lens_at(f):
    """The lens, with a gentle breathing and a punch-in at the eruption."""
    L = _LENS(f)
    L *= 1.0 - 0.06 * float(bell(f, T['erupt'] + 4, 10))
    return L


def focus_at(f, cam):
    """Distance to what matters (and the aperture): the mountain, the dragon, the jhumka."""
    if T['erupt'] <= f < T['sky']:
        d = float(np.linalg.norm(dragon_head(f) - cam))
        return d, 5.6
    if f >= T['back']:
        return float(np.linalg.norm(np.array([0.0, 0.0, JH_BASE]) - cam)), 2.8
    return float(np.linalg.norm(A - cam)), 11.0


# the camera's exposure, like a cinematographer riding the iris: down for the blast, the close pass and the
# mouth of the volcano; up a touch under the dark ash; settled for the product
_EXPO = kit.Track([(1, 0.0), (T['dive'], 0.0), (T['under'], -0.3), (T['push'], -0.4), (T['erupt'] - 2, -0.5),
                   (T['erupt'] + 8, -1.4), (T['climb'], -1.0), (T['circle'], -0.8), (T['toward'], -0.9),
                   (T['pass_'], -1.5), (T['sky'], -1.4), (T['sky_end'], -1.0), (T['base'], -0.7), (T['flank'], -0.8),
                   (T['rim'], -2.0), (814, -2.4), (T['back'], -1.0), (T['rise'], -1.3), (T['rise'] + 24, -1.7), (T['title'], -1.95), (END, -2.0)])


def exposure_at(f):
    return float(os.environ.get('FILM_EXPOSURE_OFFSET', '-0.5')) + float(_EXPO(f))


def unexposed(f, at=0.0):
    """Brightness that cancels the exposure ride: the product and the words keep their true values."""
    return 2.0 ** (-(exposure_at(f) - at))


class Camera:
    def __init__(self):
        cd = bpy.data.cameras.new('Lens')
        cd.sensor_fit = 'VERTICAL'
        cd.sensor_height = 24.0
        cd.clip_start = 0.2
        cd.clip_end = 6000.0
        cd.dof.use_dof = True
        self.ob = kit.link(bpy.data.objects.new('Camera', cd))
        bpy.context.scene.camera = self.ob
        fire.CAMERA_POS[0] = camera_pos

    def update(self, ctx):
        f = ctx.f
        pos = camera_pos(f)
        tgt = camera_target(f)
        yaw, pitch, roll = shake(f)
        fwd = norm(tgt - pos)
        right = norm(np.cross(fwd, [0.0, 0.0, 1.0]))
        up = np.cross(right, fwd)
        dist = float(np.linalg.norm(tgt - pos))
        tgt = tgt + right * math.tan(yaw) * dist + up * math.tan(pitch) * dist
        m = kit.look_at(pos, tgt, roll=math.radians(_ROLL(f)) + roll)
        self.ob.matrix_world = m
        lens = lens_at(f)
        cd = self.ob.data
        cd.lens = lens
        d, fstop = focus_at(f, pos)
        cd.dof.focus_distance = d
        cd.dof.aperture_fstop = fstop
        ctx.cam_pos, ctx.cam_fwd, ctx.cam_up, ctx.cam_right = kit.basis_from_matrix(m)
        ctx.lens = lens
        bpy.context.scene.view_settings.exposure = exposure_at(f)


# ============================================================================================ the jhumka
JH_H = 15.0                                       # its height in the world (the photo's aspect sets the width)
RISE = (T['rise'], T['rise'] + 52)


class Jhumka:
    """The real product photograph (cut out), rising molten out of the crater and cooling to its true colours."""

    def __init__(self):
        path = os.path.join(kit.ASSETS, 'p1.png')
        self.img = bpy.data.images.load(path)
        w, h = self.img.size
        self.w = JH_H * w / h
        m, g = kit.material('Jhumka', blended=True)
        tex = g.node('ShaderNodeTexImage')
        tex.image = self.img
        tex.interpolation = 'Cubic'
        col = g.out(tex, 'Color')
        alpha = g.out(tex, 'Alpha')
        heat = g.uniform(self.heat, 'heat')
        lum = g.out(g.node('ShaderNodeRGBToBW', Color=col), 'Val')
        hot = g.mul(g.add(lum, 0.25), heat)
        glow = g.ramp(hot, [(0.0, (0.0, 0.0, 0.0)), (0.2, (0.7, 0.05, 0.0)), (0.5, (1.0, 0.36, 0.03)),
                            (0.8, (1.0, 0.75, 0.3)), (1.0, (1.0, 0.95, 0.8))])
        # the photo is self-lit (it is already lit in the studio) but takes a warm kiss from the fire around it
        base = g.mix(g.mul(heat, 0.85), col, glow)
        warm = g.mix(0.18, base, (1.0, 0.55, 0.25), blend='MULTIPLY')
        em = g.emission(warm, g.add(g.uniform(lambda f: 0.95 * unexposed(f), 'expo'), g.mul(heat, 5.0)))
        g.surface(g.over(alpha, em))
        self.mat = m
        me = bpy.data.meshes.new('JhumkaCard')
        hw = self.w / 2
        me.from_pydata([(-hw, 0, -JH_H / 2), (hw, 0, -JH_H / 2), (hw, 0, JH_H / 2), (-hw, 0, JH_H / 2)], [], [(0, 1, 2, 3)])
        uvl = me.uv_layers.new(name='UVMap')
        uvl.data.foreach_set('uv', [0, 0, 1, 0, 1, 1, 0, 1])
        me.materials.append(m)
        me.update()
        self.ob = kit.link(bpy.data.objects.new('Jhumka', me))
        self.ob.visible_shadow = False
        # a soft halo behind it while it is still hot
        hm, hg = kit.material('JhumkaHalo', blended=True)
        huv = hg.out(hg.node('ShaderNodeUVMap'), 'UV')
        hx, hy, hz = hg.sep(huv)
        hd = hg.vmath('LENGTH', hg.comb(hg.sub(hx, 0.5), hg.sub(hy, 0.5), 0.0))
        halo = hg.math('POWER', hg.maprange(hd, 0.5, 0.0, 0.0, 1.0), 2.0)
        hg.surface(hg.additive((1.0, 0.42, 0.1), hg.mul(halo, hg.uniform(lambda f: 0.8 * self.heat(f) + 0.08, 'halo'))))
        hme = bpy.data.meshes.new('JhumkaHalo')
        s = JH_H * 1.25
        hme.from_pydata([(-s, 0.4, -s), (s, 0.4, -s), (s, 0.4, s), (-s, 0.4, s)], [], [(0, 1, 2, 3)])
        huvl = hme.uv_layers.new(name='UVMap')
        huvl.data.foreach_set('uv', [0, 0, 1, 0, 1, 1, 0, 1])
        hme.materials.append(hm)
        hme.update()
        self.halo = kit.link(bpy.data.objects.new('JhumkaHalo', hme))
        self.halo.parent = self.ob
        self.halo.visible_shadow = False
        self.key = kit.light('JhumkaKey', 'AREA', 0, (1.0, 0.82, 0.68), 1.0, (0, 0, -500), shadow=False)
        self.key.data.size = 8.0
        fire.JHUMKA_POSE = self.pose

    @staticmethod
    def heat(f):
        """1 = white hot out of the magma, cooling over two seconds to a warm afterglow."""
        if f < RISE[0]:
            return 1.0
        return float(0.03 + 0.97 * math.exp(-(f - RISE[0]) / 22.0))

    @staticmethod
    def rise(f):
        u = (f - RISE[0]) / (RISE[1] - RISE[0])
        return float(kit.ease_out(u, 3.2)) if u > 0 else 0.0

    def centre(self, f):
        e = self.rise(f)
        z = lerp(terrain.CRATER_FLOOR - JH_H, JH_BASE, e) + 0.25 * math.sin(f * 0.06) * e
        return np.array([0.0, 0.0, z])

    def pose(self, f):
        c = self.centre(f)
        cam = camera_pos(f)
        d = norm(np.array([cam[0] - c[0], cam[1] - c[1], 0.0]))
        right = np.array([-d[1], d[0], 0.0])
        return c, self.w, JH_H, right

    def update(self, ctx):
        f = ctx.f
        shown = f >= RISE[0] - 2
        self.ob.hide_render = self.ob.hide_viewport = not shown
        self.halo.hide_render = self.halo.hide_viewport = not shown
        if not shown:
            self.key.data.energy = 0
            return
        c = self.centre(f)
        d = norm(np.array([ctx.cam_pos[0] - c[0], ctx.cam_pos[1] - c[1], 0.0]))
        yaw = math.atan2(d[0], -d[1])
        sway = math.radians(2.0) * math.sin(f * 0.07) * self.rise(f)
        self.ob.location = tuple(c)
        self.ob.rotation_euler = (0.0, sway, yaw)
        self.key.location = tuple(c + d * 14 + np.array([0, 0, 8]))
        self.key.rotation_euler = kit.look_at(c + d * 14 + np.array([0, 0, 8]), c).to_euler()
        self.key.data.energy = 3500.0 * self.rise(f)


# ============================================================================================ the words
LINES = [('These earrings are', -0.6, 0.072), ('as hot as you.', -0.77, 0.118)]
TITLE_IN = T['title']


class Title:
    """Two lines in the lower third, gold, revealed by a glowing wipe and settling into place. They live in camera
    space and are rescaled with the lens, so their size on screen never changes while the camera breathes."""

    def __init__(self, camera):
        font_path = os.path.join(kit.ASSETS, 'f1.ttf')
        try:
            self.font = bpy.data.fonts.load(font_path)
        except Exception:
            self.font = None
            kit.log_exc('font')
        self.rig = kit.link(bpy.data.objects.new('TitleRig', None))
        self.rig.parent = camera.ob
        self.objs = []
        sm, sg = kit.material('TitleScrim', blended=True)
        suv = sg.out(sg.node('ShaderNodeUVMap'), 'UV')
        sx, sy, sz = sg.sep(suv)
        shade = sg.mul(sg.maprange(sy, 1.0, 0.25, 0.0, 0.62), sg.uniform(lambda f: float(smoothstep(TITLE_IN - 6, TITLE_IN + 12, f)), 'scrim'))
        sg.surface(sg.over(shade, sg.emission((0.0, 0.0, 0.0), 0.0)))
        sme = bpy.data.meshes.new('TitleScrim')
        sme.from_pydata([(-0.8, -1.02, -0.01), (0.8, -1.02, -0.01), (0.8, -0.38, -0.01), (-0.8, -0.38, -0.01)], [], [(0, 1, 2, 3)])
        suvl = sme.uv_layers.new(name='UVMap')
        suvl.data.foreach_set('uv', [0, 0, 1, 0, 1, 1, 0, 1])
        sme.materials.append(sm)
        sme.update()
        self.scrim = kit.link(bpy.data.objects.new('TitleScrim', sme))
        self.scrim.parent = self.rig
        self.scrim.visible_shadow = False
        for i, (text, y, size) in enumerate(LINES):
            m, g = kit.material(f'TitleLine{i}', blended=True)
            co = g.coords('Object')
            x, yy, z = g.sep(co)
            span = size * len(text) * 0.48
            edge = g.uniform(lambda f, i=i: self.wipe(f, i), f'wipe{i}')
            xn = g.maprange(x, -span / 2, span / 2, 0.0, 1.0)
            shown = g.maprange(g.sub(xn, edge), 0.0, -0.08, 0.0, 1.0)
            front = g.mul(g.maprange(g.math('ABSOLUTE', g.sub(xn, edge)), 0.06, 0.0, 0.0, 1.0), g.uniform(lambda f, i=i: 1.0 - self.settled(f, i), f'front{i}'))
            grad = g.maprange(z, -size * 0.3, size * 0.8, 0.0, 1.0)
            gold = g.mix(grad, (1.0, 0.62, 0.28), (1.0, 0.9, 0.65))
            col = g.mix(front, gold, (1.0, 0.98, 0.9))
            a = g.mul(shown, g.uniform(lambda f, i=i: self.alpha(f, i), f'alpha{i}'))
            g.surface(g.over(a, g.emission(col, g.mul(g.add(2.2, g.mul(front, 6.0)), g.uniform(lambda f: unexposed(f, -0.9), f'texpo{i}')))))
            cu = bpy.data.curves.new(f'TitleText{i}', 'FONT')
            cu.body = text
            cu.align_x = 'CENTER'
            cu.align_y = 'CENTER'
            cu.size = size
            if self.font:
                cu.font = self.font
            ob = kit.link(bpy.data.objects.new(f'Title{i}', cu))
            ob.data.materials.append(m)
            ob.parent = self.rig
            ob.location = (0.0, y, 0.0)
            ob.visible_shadow = False
            self.objs.append(ob)

    @staticmethod
    def start(i):
        return TITLE_IN + i * 10

    def wipe(self, f, i):
        return float(kit.ease_out((f - self.start(i)) / 22.0, 2.5)) * 1.1

    def settled(self, f, i):
        return float(smoothstep(self.start(i) + 18, self.start(i) + 30, f))

    def alpha(self, f, i):
        return float(smoothstep(self.start(i) - 2, self.start(i) + 4, f))

    def update(self, ctx):
        f = ctx.f
        d = 8.0
        s = d * 12.0 / ctx.lens
        self.rig.location = (0.0, 0.0, -d)
        self.rig.scale = (s, s, s)
        for i, ob in enumerate(self.objs):
            y = LINES[i][1]
            rise = 1.0 - float(kit.ease_out((f - self.start(i)) / 26.0, 3.0))
            ob.location = (0.0, y - 0.035 * rise, 0.0)
            ob.hide_render = ob.hide_viewport = f < self.start(i) - 2


# ============================================================================================ render settings
def setup_render(pct=None, samples=None):
    sc = bpy.context.scene
    r = sc.render
    for eng in ('BLENDER_EEVEE', 'BLENDER_EEVEE_NEXT'):
        try:
            r.engine = eng
            break
        except Exception:
            continue
    r.resolution_x, r.resolution_y = kit.W, kit.H
    r.resolution_percentage = int(pct or os.environ.get('FILM_PCT', 100))
    r.fps = FPS
    sc.frame_start, sc.frame_end = 1, END
    r.film_transparent = False
    threads = int(os.environ.get('FILM_THREADS', '0'))
    if threads:
        r.threads_mode = 'FIXED'
        r.threads = threads
    ee = sc.eevee
    for a, v in (('taa_render_samples', int(samples or os.environ.get('FILM_SAMPLES', 24))),
                 ('use_shadows', True), ('use_volumetric_shadows', True),
                 ('volumetric_tile_size', os.environ.get('FILM_VOL_TILE', '4' if int(pct or os.environ.get('FILM_PCT', 100)) <= 50 else '8')),
                 ('volumetric_samples', 48), ('shadow_pool_size', '1024'), ('volumetric_start', 0.5), ('volumetric_end', 2600.0),
                 ('volumetric_sample_distribution', 0.92), ('volumetric_light_clamp', 0.0), ('volumetric_ray_depth', 8),
                 ('use_raytracing', False), ('shadow_ray_count', 1), ('shadow_step_count', 6), ('use_gtao', True),
                 ('gtao_distance', 2.0), ('use_bloom', True), ('bloom_intensity', 0.08)):
        if hasattr(ee, a):
            try:
                setattr(ee, a, v)
            except Exception as ex:
                log(f'eevee {a}: {ex}')
    try:
        r.use_motion_blur = False
    except Exception:
        pass
    vs = sc.view_settings
    for vt in (os.environ.get('FILM_VIEW', 'Standard'), 'Standard', 'AgX'):
        try:
            vs.view_transform = vt
            break
        except Exception:
            continue
    for lk in (os.environ.get('FILM_LOOK', 'Medium High Contrast'), 'Medium High Contrast', 'None'):
        try:
            vs.look = lk
            break
        except Exception:
            continue
    vs.exposure = float(os.environ.get('FILM_EXPOSURE', '-0.9'))
    vs.gamma = 1.0
    r.image_settings.file_format = 'PNG'
    r.image_settings.color_depth = '8'
    r.image_settings.compression = 15


# ============================================================================================ build
FILM = {}


def build():
    t0 = time.time()
    kit.reset_scene()
    setup_render()
    FILM['terrain'] = terrain.build()
    FILM['atmosphere'] = atmosphere.build()
    FILM['dragon'] = dragon.build()
    FILM['fire'] = fire.build()
    cam = Camera()
    FILM['camera'] = cam
    kit.register(0, 'camera', cam.update)
    jh = Jhumka()
    FILM['jhumka'] = jh
    kit.register(50, 'jhumka', jh.update)
    title = Title(cam)
    FILM['title'] = title
    kit.register(55, 'title', title.update)
    kit.install_handler()
    bpy.context.scene.frame_set(1)
    log(f'built in {time.time() - t0:.1f}s')


# ============================================================================================ checks before a long render
def check_film():
    """Walk the whole film without rendering and test what a viewer would notice. Returns a list of problems."""
    problems = []
    near = (1e9, 0)
    for f in range(1, END + 1, 2):
        p = camera_pos(f)
        g = float(terrain.height(p[0], p[1]))
        if p[2] < g + 1.2:
            problems.append(f'frame {f}: camera {p[2] - g:.1f} above the ground (inside the rock?)')
        t = camera_target(f)
        if np.linalg.norm(t - p) < 1.0:
            problems.append(f'frame {f}: target sits on the lens')
        if dragon.visible(f):
            S, Tn, Nn, Bn = dragon.spine(f)
            d = np.linalg.norm(S - p, axis=1) - dragon.radius(np.arange(dragon.RINGS) / (dragon.RINGS - 1))
            if d.min() < near[0]:
                near = (float(d.min()), f)
            if d.min() < 2.5:
                problems.append(f'frame {f}: the dragon passes {d.min():.1f} from the lens (it would fill/clip the frame)')
    log(f'check: closest dragon pass {near[0]:.1f} units at frame {near[1]}')
    # the jhumka must sit inside the final frame, clear of the words
    for f in (T['title'], END):
        pos = camera_pos(f)
        fwd = norm(camera_target(f) - pos)
        right = norm(np.cross(fwd, [0, 0, 1.0]))
        up = np.cross(right, fwd)
        L = lens_at(f)
        c = np.array([0.0, 0.0, JH_BASE])
        rel = c - pos
        depth = float(np.dot(rel, fwd))
        half_h = depth * 12.0 / L
        half_w = half_h * kit.W / kit.H
        x = float(np.dot(rel, right)) / half_w
        y = float(np.dot(rel, up)) / half_h
        top = (float(np.dot(rel, up)) + JH_H / 2) / half_h
        bottom = (float(np.dot(rel, up)) - JH_H / 2) / half_h
        log(f'check: frame {f} jhumka at x {x:+.2f} y {y:+.2f}, spans {bottom:+.2f}..{top:+.2f} of the half-height')
        if abs(x) > 0.25:
            problems.append(f'frame {f}: the jhumka is off centre ({x:+.2f})')
        if top > 0.92:
            problems.append(f'frame {f}: the jhumka is cut by the top edge')
        if bottom < LINES[0][1] + 0.12:
            problems.append(f'frame {f}: the jhumka runs into the words')
    # the sun must actually be on screen when the camera turns up to it
    ctx = kit.Ctx(T['sky_end'])
    pos = camera_pos(T['sky_end'])
    fwd = norm(camera_target(T['sky_end']) - pos)
    ctx.cam_fwd = fwd
    ctx.cam_right = norm(np.cross(fwd, [0, 0, 1.0]))
    ctx.cam_up = np.cross(ctx.cam_right, fwd)
    ctx.lens = lens_at(T['sky_end'])
    s = atmosphere.sun_on_screen(ctx)
    log(f'check: sun on screen at the sky shot: {s}')
    if s is None or abs(s[0]) > 0.9 or abs(s[1]) > 0.9:
        problems.append('the sun is not in frame at the sky shot')
    for p in problems[:40]:
        log('CHECK ' + p)
    log(f'check: {len(problems)} problem(s)')
    return problems


# ============================================================================================ cues for the score
def export_cues(path=None):
    """Every moment the music and sound effects must hit, in seconds, written as JSON for the score."""
    import json
    sec = lambda f: round((f - 1) / FPS, 3)
    roars = []
    prev = 0.0
    for f in range(1, END + 1):
        r = dragon.roar(f)
        if r > 0.5 and prev <= 0.5:
            roars.append(sec(f))
        prev = r
    cues = {
        'fps': FPS, 'duration': END / FPS,
        'shots': {k: sec(v) for k, v in T.items()},
        'erupt': sec(T['erupt']), 'blast': sec(T['erupt'] + 3),
        'roars': roars,
        'pass': sec(T['pass_']),
        'lightning': [sec(f0) for f0, _ in atmosphere.Lightning.STRIKES],
        'jhumka_rise': sec(RISE[0]), 'jhumka_settled': sec(RISE[1]),
        'title': [sec(Title.start(i)) for i in range(len(LINES))],
        'rumble': [[sec(f), round(float(terrain.rumble(f)), 3)] for f in range(1, END + 1, 6)],
        'dragon_near': [[sec(f), round(float(np.linalg.norm(dragon.head_pos(f) - camera_pos(f))), 1)]
                        for f in range(T['erupt'], T['sky_end'], 4)],
    }
    path = path or os.path.join(kit.OUT, 'cues.json')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(cues, fh, indent=1)
    log(f'cues written: {path}')
    return cues


# ============================================================================================ rendering
def render_frames(frames, folder, pct=None):
    sc = bpy.context.scene
    if pct:
        sc.render.resolution_percentage = int(pct)
    os.makedirs(folder, exist_ok=True)
    for f in frames:
        path = os.path.join(folder, f'f_{f:04d}.png')
        if os.path.exists(path) and os.path.getsize(path) > 0 and os.environ.get('FILM_FORCE') != '1':
            continue
        t0 = time.time()
        sc.frame_set(f)
        sc.render.filepath = path
        bpy.ops.render.render(write_still=True)
        ms = ', '.join(f'{k} {v:.0f}ms' for k, v in kit.LAST['ms'].items())
        log(f'frame {f} {time.time() - t0:.1f}s | {ms} | {FILM["fire"].report()}')


def main(argv):
    build()
    if not argv:
        return
    mode = argv[0]
    if mode == 'check':
        check_film()
        export_cues()
    elif mode == 'stills':
        check_film()
        frames = [int(x) for x in argv[1].split(',')]
        pct = int(argv[2]) if len(argv) > 2 else 50
        render_frames(frames, os.path.join(kit.OUT, 'stills'), pct)
    elif mode == 'range':
        f0, f1 = int(argv[1]), int(argv[2])
        render_frames(range(f0, f1 + 1), os.path.join(kit.OUT, 'frames'))
    log('done')


if __name__ == '__main__':
    args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    try:
        main(args)
    except Exception:
        kit.log_exc('director')
        if bpy.app.background:
            sys.exit(1)
