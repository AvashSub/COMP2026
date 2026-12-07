"""Animations of one landing.

* animate_2d       : planet view + zooming chase camera (2D)
* animate_3d       : planet as a sphere + follow camera (3D)
* animate_multicam : four cameras at once -- planet view, chase camera,
                     close-up orbit camera, and an onboard camera

The rocket is a real model, not a line: a pointed ogive nose cone, a white
body with a black interstage band, four fins, four landing legs, an engine
bell and a flickering plume whose length follows the throttle. The base of the
legs is the tracked point r, so the feet touch the pad at touchdown.

The onboard camera is a small ray tracer. Each pixel's ray is intersected with
the planet sphere and shaded: sunlight, a procedural terrain texture whose fine
detail fades in as the ground gets closer, and the pad with its ring and "H".
The rocket's own body, legs and plume are drawn over the image from the same
camera, so they stay fixed in the frame the way a camera bolted to a booster sees them.

All views share one frame schedule: one frame per second during the coast,
then more frames per second near the ground. The on-screen clock always shows
true simulated time.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle, Polygon
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import rocket3d as R

P = R.P
BG = "#0b0d17"
GROUND = "#b5764a"
RIM = "#d9a27a"
TRAIL = "#5fc4ff"
SUN = np.array([0.55, 0.35, 0.76]) / np.linalg.norm([0.55, 0.35, 0.76])

# ----------------------------------------------------------------------
# Rocket geometry (body frame: base of the legs at the origin, nose along +z)
# ----------------------------------------------------------------------

RB = P.radius                 # body radius, 1 m
Z_BELL, Z_THROAT = 0.35, 1.3  # bell exit and throat heights
Z_BODY_TOP = 10.5             # where the nose cone starts
Z_TIP = P.length              # 14 m


def _nose_r(z):
    s = (z - Z_BODY_TOP) / (Z_TIP - Z_BODY_TOP)
    return RB * (1.0 - s**2)          # tangent ogive: smooth at the base, pointed at the tip


def _profile():
    """(z, r, part) rings for the revolved parts, bottom to top."""
    rings = [(Z_BELL, 0.78, "bell"), (0.8, 0.55, "bell"), (Z_THROAT, 0.40, "bell"),
             (Z_THROAT, RB, "body"), (7.6, RB, "body"), (7.6, RB, "band"), (8.3, RB, "band"),
             (8.3, RB, "body"), (Z_BODY_TOP, RB, "body")]
    for z in np.linspace(Z_BODY_TOP, Z_TIP, 9)[1:]:
        rings.append((z, max(_nose_r(z), 0.0), "nose"))
    return rings


PART_COLOR = {"bell": "#3d3d44", "body": "#eeeeee", "band": "#1e1e24", "nose": "#d8332f",
              "fin": "#2a2a33", "leg": "#55555f"}


def rocket_mesh(n_seg=18):
    """List of (verts (k,3) in body frame, part) faces for the whole vehicle."""
    faces = []
    ang = np.linspace(0, 2 * np.pi, n_seg + 1)
    rings = _profile()
    for (z0, r0, p0), (z1, r1, p1) in zip(rings[:-1], rings[1:]):
        if z1 == z0 and p1 != p0:
            continue
        part = p1 if p1 in ("nose", "band") else p0
        if p0 == "band" and p1 == "body":
            part = "body"
        for a0, a1 in zip(ang[:-1], ang[1:]):
            v = np.array([[r0 * np.cos(a0), r0 * np.sin(a0), z0], [r0 * np.cos(a1), r0 * np.sin(a1), z0],
                          [r1 * np.cos(a1), r1 * np.sin(a1), z1], [r1 * np.cos(a0), r1 * np.sin(a0), z1]])
            faces.append((v, part))
    # four fins near the base
    fin = np.array([[RB, 1.4], [1.9, 1.4], [1.9, 2.5], [RB, 4.0]])
    for a in np.radians([0, 90, 180, 270]):
        c, s_ = np.cos(a), np.sin(a)
        faces.append((np.c_[fin[:, 0] * c, fin[:, 0] * s_, fin[:, 1]], "fin"))
    # four landing legs (thin plates) reaching the ground
    for a in np.radians([45, 135, 225, 315]):
        c, s_ = np.cos(a), np.sin(a)
        t = np.array([-s_, c, 0.0]) * 0.16
        top = np.array([RB * c, RB * s_, 4.3]); foot = np.array([3.1 * c, 3.1 * s_, 0.0])
        faces.append((np.array([top - t, top + t, foot + t, foot - t]), "leg"))
        pad = np.array([3.1 * c, 3.1 * s_, 0.02])
        faces.append((np.array([pad + [-.35, -.35, 0], pad + [.35, -.35, 0], pad + [.35, .35, 0], pad + [-.35, .35, 0]]), "leg"))
    return faces


MESH = rocket_mesh()


def plume_mesh(thr, t, n_seg=14):
    """Exhaust cone below the bell; length follows throttle, with a flicker."""
    if thr <= 0.02:
        return []
    L = (3.0 + 13.0 * thr) * (1.0 + 0.12 * np.sin(37.0 * t) + 0.06 * np.sin(91.0 * t))
    ang = np.linspace(0, 2 * np.pi, n_seg + 1)
    faces = []
    for r0, r1, z0, z1, col in ((0.72, 1.25, Z_BELL, Z_BELL - 0.45 * L, "#ffb347"),
                                (1.25, 0.0, Z_BELL - 0.45 * L, Z_BELL - L, "#ff7a1a"),
                                (0.45, 0.0, Z_BELL, Z_BELL - 0.35 * L, "#fff3b0")):
        for a0, a1 in zip(ang[:-1], ang[1:]):
            faces.append((np.array([[r0 * np.cos(a0), r0 * np.sin(a0), z0], [r0 * np.cos(a1), r0 * np.sin(a1), z0],
                                    [r1 * np.cos(a1), r1 * np.sin(a1), z1], [r1 * np.cos(a0), r1 * np.sin(a0), z1]]), col))
    return faces


def body_to_world(q, verts):
    return R.q_rotate(np.repeat(q[None], len(verts), 0), verts)


def _shade(color, normal):
    rgb = np.array(plt.matplotlib.colors.to_rgb(color))
    lam = 0.5 + 0.5 * max(0.0, float(normal @ SUN))
    return np.clip(rgb * lam, 0, 1)


def world_faces(pos, q, faces, scale=1.0, shade=True):
    """Transform body-frame faces to world polygons with simple sun shading."""
    polys, cols = [], []
    for v, part in faces:
        w = pos + scale * body_to_world(q, v)
        polys.append(w)
        col = PART_COLOR.get(part, part)
        if shade and len(w) >= 3:
            n = np.cross(w[1] - w[0], w[2] - w[0]); nn = np.linalg.norm(n)
            n = n / nn if nn > 0 else np.zeros(3)
            centre = w.mean(0) - pos
            if n @ centre < 0:
                n = -n                      # outward-facing for a convex-ish body
            cols.append(_shade(col, n))
        else:
            cols.append(plt.matplotlib.colors.to_rgb(col))
    return polys, cols


# ----------------------------------------------------------------------
# 2D silhouette (side view in the body x-z plane)
# ----------------------------------------------------------------------

def _silhouette_parts():
    zs = np.linspace(Z_BODY_TOP, Z_TIP, 12)
    nose_r = _nose_r(zs)
    body = np.array([[-0.40, Z_THROAT], [-RB, Z_THROAT], [-RB, Z_BODY_TOP]] +
                    [[-r, z] for z, r in zip(zs, nose_r)][1:] +
                    [[r, z] for z, r in zip(zs[::-1], nose_r[::-1])][:-1] +
                    [[RB, Z_BODY_TOP], [RB, Z_THROAT], [0.40, Z_THROAT]])
    nose = np.array([[-r, z] for z, r in zip(zs, nose_r)] + [[r, z] for z, r in zip(zs[::-1], nose_r[::-1])])
    band = np.array([[-RB, 7.6], [RB, 7.6], [RB, 8.3], [-RB, 8.3]])
    bell = np.array([[-0.40, Z_THROAT], [0.40, Z_THROAT], [0.78, Z_BELL], [-0.78, Z_BELL]])
    fin_l = np.array([[-RB, 1.4], [-1.9, 1.4], [-1.9, 2.5], [-RB, 4.0]])
    fin_r = fin_l * [-1, 1]
    leg_l = np.array([[-RB, 4.3], [-RB - 0.15, 4.3], [-3.1 - 0.15, 0.0], [-3.1 + 0.15, 0.0]])
    leg_r = leg_l * [-1, 1]
    return [(body, "#eeeeee"), (band, "#1e1e24"), (nose, "#d8332f"), (bell, "#3d3d44"),
            (fin_l, "#2a2a33"), (fin_r, "#2a2a33"), (leg_l, "#55555f"), (leg_r, "#55555f")]


SIL = _silhouette_parts()


def _plume_2d(thr, t):
    if thr <= 0.02:
        return np.zeros((3, 2)), np.zeros((3, 2))
    L = (3.0 + 13.0 * thr) * (1.0 + 0.12 * np.sin(37.0 * t) + 0.06 * np.sin(91.0 * t))
    outer = np.array([[-0.72, Z_BELL], [0.72, Z_BELL], [1.2, Z_BELL - 0.45 * L], [0.0, Z_BELL - L], [-1.2, Z_BELL - 0.45 * L]])
    core = np.array([[-0.45, Z_BELL], [0.45, Z_BELL], [0.0, Z_BELL - 0.4 * L]])
    return outer, core


class Rocket2D:
    """Patches for the rocket silhouette and plume on a 2D axes."""

    def __init__(self, ax, z=6):
        self.plume = Polygon(np.zeros((3, 2)), closed=True, color="#ff7a1a", alpha=0.9, zorder=z, lw=0)
        self.core = Polygon(np.zeros((3, 2)), closed=True, color="#fff3b0", alpha=0.95, zorder=z + 0.1, lw=0)
        ax.add_patch(self.plume); ax.add_patch(self.core)
        self.parts = []
        for k, (shape, col) in enumerate(SIL):
            p = Polygon(np.zeros((3, 2)), closed=True, facecolor=col, edgecolor="#111111",
                        lw=0.4, zorder=z + 0.2 + 0.01 * k)
            ax.add_patch(p); self.parts.append((p, shape))

    def set_visible(self, on):
        for p, _ in self.parts:
            p.set_visible(on)
        self.plume.set_visible(on); self.core.set_visible(on)

    def update(self, x, z, bx, bz, scale, thr, t):
        ux, uz = bx, bz                      # body axis in the plane
        px, pz = uz, -ux                     # perpendicular ("body x" in the plane)
        T = lambda pts: np.c_[x + scale * (pts[:, 0] * px + pts[:, 1] * ux),
                              z + scale * (pts[:, 0] * pz + pts[:, 1] * uz)]
        for p, shape in self.parts:
            p.set_xy(T(shape))
        outer, core = _plume_2d(thr, t)
        self.plume.set_xy(T(outer)); self.core.set_xy(T(core))


class Burst:
    """A simple starburst for a hard impact, growing over the final frames."""

    def __init__(self, ax, z=9):
        self.outer = Polygon(np.zeros((3, 2)), closed=True, color="#ff6a00", alpha=0.85, zorder=z, lw=0, visible=False)
        self.inner = Polygon(np.zeros((3, 2)), closed=True, color="#ffe27a", alpha=0.95, zorder=z + 0.1, lw=0, visible=False)
        ax.add_patch(self.outer); ax.add_patch(self.inner)
        rng = np.random.default_rng(5)
        self.jit = rng.uniform(0.55, 1.0, 22)

    def update(self, x, z, size, on):
        self.outer.set_visible(on); self.inner.set_visible(on)
        if not on:
            return
        ang = np.linspace(0, 2 * np.pi, 22, endpoint=False)
        rad = np.where(np.arange(22) % 2 == 0, 1.0, 0.45) * self.jit
        star = lambda k: np.c_[x + k * size * rad * np.cos(ang), z + 0.35 * size + k * size * rad * np.sin(ang)]
        self.outer.set_xy(star(1.0)); self.inner.set_xy(star(0.55))


# ----------------------------------------------------------------------
# Shared helpers
# ----------------------------------------------------------------------

def _episode(traj, k):
    r = traj["r"][:, k]
    h = np.linalg.norm(r, axis=1) - P.R_p
    end = int(np.argmax(h <= 0)) if (h <= 0).any() else len(r) - 1
    q = traj["q"][: end + 1, k]
    return dict(t=traj["t"][: end + 1], r=r[: end + 1], v=traj["v"][: end + 1, k],
                q=q, thr=traj["thr"][: end + 1, k], h=h[: end + 1],
                mf=traj["mf"][: end + 1, k],
                b=R.q_body_axis(q), bx=R.q_body_x(q), end=end)


def frame_schedule(ep, hold=12):
    """Frame indices: 1 s apart high up, 0.5 s below 2 km, 0.2 s below 300 m."""
    t, h = ep["t"], ep["h"]
    frames, last = [0], t[0]
    for i in range(1, len(t)):
        gap = 1.0 if h[i] > 2000 else (0.5 if h[i] > 300 else 0.2)
        if t[i] - last >= gap - 1e-9:
            frames.append(i); last = t[i]
    if frames[-1] != len(t) - 1:
        frames.append(len(t) - 1)
    return frames + [len(t) - 1] * hold


def _hud(ep, j):
    u = ep["r"][j] / np.linalg.norm(ep["r"][j])
    tilt = np.degrees(np.arccos(np.clip(ep["b"][j] @ u, -1, 1)))
    dist = P.R_p * np.arccos(np.clip(u[2], -1, 1))
    return (f"t={ep['t'][j]:6.1f} s   alt={max(ep['h'][j], 0):8.1f} m   speed={np.linalg.norm(ep['v'][j]):6.1f} m/s   "
            f"nose from vertical={tilt:5.1f} deg   throttle={100*ep['thr'][j]:3.0f}%   to pad={dist:7.1f} m")


def fuel_colour(frac):
    """Green when full, amber below 50%, red below 20%."""
    return "#5ad17a" if frac > 0.5 else ("#ffb347" if frac > 0.2 else "#ff5a5a")


def add_fuel_bar(fig, rect, m_full):
    """A horizontal fuel gauge in figure coordinates rect = [x, y, w, h].
    Returns update(mf, thr) that redraws it for propellant mass mf (kg)."""
    ax = fig.add_axes(rect)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_facecolor("#1b2030")
    for sp in ax.spines.values():
        sp.set_color("#8a93a8"); sp.set_linewidth(1.0)
    for f in (0.25, 0.5, 0.75):
        ax.axvline(f, color="#0b0d17", lw=1.0, zorder=3)
    bar = ax.barh(0.5, 1.0, height=1.0, left=0, color=fuel_colour(1.0), zorder=2)[0]
    burn = ax.barh(0.5, 0.0, height=1.0, left=0, color="#ffffff", alpha=0.35, zorder=2.5)[0]
    label = fig.text(rect[0] - 0.008, rect[1] + rect[3] / 2, "FUEL", color="#e0e0e0", ha="right",
                     va="center", family="monospace", fontsize=9, weight="bold")
    val = fig.text(rect[0] + rect[2] + 0.008, rect[1] + rect[3] / 2, "", color="#e0e0e0", ha="left",
                   va="center", family="monospace", fontsize=9)

    def update(mf, thr=0.0):
        frac = float(np.clip(mf / m_full, 0.0, 1.0))
        bar.set_width(frac); bar.set_color(fuel_colour(frac))
        # a pale flicker at the right end of the bar while the engine burns
        w = 0.03 * float(np.clip(thr, 0, 1)) if frac > 0 else 0.0
        burn.set_x(max(frac - w, 0.0)); burn.set_width(w)
        val.set_text(f"{mf:5.1f} kg  ({100*frac:3.0f}%)")

    return update


def _style2d(ax):
    ax.set_facecolor(BG); ax.set_aspect("equal"); ax.grid(False)
    ax.tick_params(colors="#888888", labelsize=7)
    for sp in ax.spines.values(): sp.set_color("#333a4d")


def _style3d(ax):
    ax.set_facecolor(BG)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.set_pane_color((0.05, 0.06, 0.1, 1.0)); a.label.set_color("#cccccc")
    ax.tick_params(colors="#888888", labelsize=7)


def _in_plane(ep):
    """Map the 3D flight into the 2D picture without losing altitude.

    The horizontal axis is distance along the approach direction (from the
    start towards the pad). The cross-track offset is folded into the radial
    direction, so every point keeps its true distance from the planet centre:
    altitude is exact and touchdown always lands on the drawn surface."""
    r = ep["r"]
    e = -r[0, :2] / max(np.linalg.norm(r[0, :2]), 1e-9)
    e = np.r_[e, 0.0]
    s_al = r @ e
    rad = np.linalg.norm(r, axis=1)
    zz = np.sqrt(np.maximum(rad**2 - s_al**2, 0.0))
    u3 = r / rad[:, None]
    t3 = e[None] - np.sum(e[None] * u3, 1, keepdims=True) * u3
    t3 /= np.maximum(np.linalg.norm(t3, axis=1, keepdims=True), 1e-12)
    bu, bt = np.sum(ep["b"] * u3, 1), np.sum(ep["b"] * t3, 1)
    u2 = np.c_[s_al, zz] / rad[:, None]
    t2 = np.c_[zz, -s_al] / rad[:, None]
    b2 = bt[:, None] * t2 + bu[:, None] * u2
    b2 /= np.maximum(np.linalg.norm(b2, axis=1, keepdims=True), 1e-9)
    return s_al, zz, b2[:, 0], b2[:, 1]


# ----------------------------------------------------------------------
# Panels (each returns an update(j, i) callable)
# ----------------------------------------------------------------------

def panel_planet_2d(ax, ep, rng):
    Rp = P.R_p
    X, Z, BX, BZ = _in_plane(ep)
    _style2d(ax)
    lim = 1.75 * Rp
    ax.set_xlim(-lim, lim); ax.set_ylim(-1.25 * Rp, 2.25 * Rp)
    sx, sy = rng.uniform(-lim, lim, 160), rng.uniform(-1.25 * Rp, 2.25 * Rp, 160)
    keep = np.hypot(sx, sy) > Rp * 1.02
    ax.scatter(sx[keep], sy[keep], s=rng.uniform(0.3, 3, keep.sum()), color="white", alpha=0.6, lw=0)
    ax.add_patch(Circle((0, 0), Rp, color=GROUND, zorder=1))
    ax.add_patch(Circle((0, 0), Rp, fill=False, color=RIM, lw=1, zorder=2))
    ax.plot([0], [Rp], marker="v", color="#ffffff", ms=7, zorder=5)
    ax.annotate("pad", (0, Rp), (0.12 * Rp, Rp * 1.18), color="#dddddd", fontsize=8,
                arrowprops=dict(arrowstyle="-", color="#888888", lw=0.7))
    ax.plot(X, Z, color="#3a4a6b", lw=1, ls=":", zorder=3)
    ax.set_title("planet view (rocket drawn 160x size)", color="#dddddd", fontsize=10)
    km = lambda v, _: f"{v/1000:.0f}"
    ax.xaxis.set_major_formatter(km); ax.yaxis.set_major_formatter(km)
    ax.set_xlabel("along the approach [km]", color="#cccccc"); ax.set_ylabel("z [km]", color="#cccccc")
    trail, = ax.plot([], [], color=TRAIL, lw=1.5, zorder=4)
    rk = Rocket2D(ax)
    burst = Burst(ax)

    def update(j, i):
        trail.set_data(X[: j + 1], Z[: j + 1])
        rk.update(X[j], Z[j], BX[j], BZ[j], 160.0, ep["thr"][j], ep["t"][j])
        boom = ep.get("crash", False) and i >= ep.get("n_flight", 1 << 30)
        rk.set_visible(not boom)
        burst.update(X[j], Z[j], 1400.0 * min(1.0, 0.35 + 0.15 * (i - ep.get("n_flight", 0))), boom)
    return update


def panel_chase_2d(ax, ep, rng):
    Rp = P.R_p
    X, Z, BX, BZ = _in_plane(ep)
    _style2d(ax)
    ax.add_patch(Circle((0, 0), Rp, color=GROUND, zorder=1))
    th = np.linspace(-P.pad_radius / Rp, P.pad_radius / Rp, 30)
    ax.plot(Rp * np.sin(th), Rp * np.cos(th) + 0.3, color="#9a9a9a", lw=4, zorder=3, solid_capstyle="butt")
    for sgn in (-1, 1):
        ax.plot([sgn * P.pad_radius] * 2, [Rp, Rp + 3], color="#ff5a5a", lw=1.5, zorder=3)
    sx2, sy2 = rng.uniform(-1, 1, 120), rng.uniform(-1, 1, 120)
    stars = ax.scatter([], [], s=1.2, color="white", alpha=0.5, lw=0, zorder=0)
    trail, = ax.plot([], [], color=TRAIL, lw=1.2, zorder=4)
    title = ax.set_title("", color="#dddddd", fontsize=10)
    ax.set_xlabel("along the approach [m]", color="#cccccc"); ax.set_ylabel("z [m]", color="#cccccc")
    rk = Rocket2D(ax)
    burst = Burst(ax)

    def update(j, i):
        x, z, bx, bz = X[j], Z[j], BX[j], BZ[j]
        alt = max(ep["h"][j], 0.0)
        half = float(np.clip(1.1 * alt + 30.0, 40.0, 3000.0))
        z_ground = np.sqrt(max(Rp**2 - x**2, 0.0))       # the surface curves away from the pad
        cz = max(z + 0.5 * P.length * bz, z_ground + 0.75 * half - 5) if alt < half else z
        ax.set_xlim(x - half, x + half); ax.set_ylim(cz - half, cz + half)
        scale = 0.14 * half / P.length
        scale = 1.0 if scale < 1.5 else scale
        rk.update(x, z, bx, bz, scale, ep["thr"][j], ep["t"][j])
        boom = ep.get("crash", False) and i >= ep.get("n_flight", 1 << 30)
        rk.set_visible(not boom)
        burst.update(x, z, 0.45 * half * min(1.0, 0.35 + 0.15 * (i - ep.get("n_flight", 0))), boom)
        trail.set_data(X[: j + 1], Z[: j + 1])
        stars.set_offsets(np.c_[x + sx2 * half, cz + sy2 * half])
        title.set_text("chase camera (true scale)" if scale <= 1.0 + 1e-9
                       else f"chase camera (rocket drawn {scale:.0f}x size)")
    return update


def panel_globe_3d(ax, ep, scale=90.0):
    Rp = P.R_p
    r = ep["r"]
    _style3d(ax)
    uu, vv = np.meshgrid(np.linspace(0, 2 * np.pi, 48), np.linspace(0, np.pi, 24))
    ax.plot_surface(Rp * np.cos(uu) * np.sin(vv), Rp * np.sin(uu) * np.sin(vv), Rp * np.cos(vv),
                    color=GROUND, alpha=0.85, linewidth=0, shade=True)
    lim = 1.5 * Rp
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim * 0.7, 2.0 * Rp)
    ax.set_box_aspect((2 * lim, 2 * lim, 2.7 * Rp))
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.plot([0], [0], [Rp * 1.01], "v", color="white", ms=6)
    ax.plot(r[:, 0], r[:, 1], r[:, 2], color="#3a4a6b", lw=1, alpha=0.7)
    ax.set_title(f"planet view (rocket drawn {scale:.0f}x size)", color="#dddddd", fontsize=10)
    ax.view_init(elev=12, azim=-60)
    trail, = ax.plot([], [], [], color=TRAIL, lw=1.5)
    coll = [None]

    def update(j, i):
        trail.set_data_3d(r[: j + 1, 0], r[: j + 1, 1], r[: j + 1, 2])
        if coll[0] is not None:
            coll[0].remove()
        faces = [f for f in MESH if f[1] in ("body", "nose", "fin")] + plume_mesh(ep["thr"][j], ep["t"][j], 8)
        polys, cols = world_faces(r[j], ep["q"][j], faces, scale=scale)
        coll[0] = Poly3DCollection(polys, facecolors=cols, linewidths=0)
        ax.add_collection3d(coll[0])
    return update


def _ground_and_pad(ax, half_extent=400, n=121):
    """Curved ground near the pad, with the pad painted into the surface
    (separate coplanar surfaces confuse matplotlib's 3D depth sorting).

    Small extents use a fine square mesh that can carry the ring and the "H".
    Larger ones use a polar mesh centred on the pad: fine near the pad,
    coarse further out, with the ring falling exactly on mesh boundaries."""
    Rp = P.R_p
    s_ = 0.45 * P.pad_radius; w = 1.6
    white, grey = (0.95, 0.95, 0.95, 1), plt.matplotlib.colors.to_rgba("#6b6b6b")
    if half_extent <= 60:
        g = np.linspace(-half_extent, half_extent, n)
        GX, GY = np.meshgrid(g, g)
        cx, cy = 0.5 * (GX[1:, 1:] + GX[:-1, :-1]), 0.5 * (GY[1:, 1:] + GY[:-1, :-1])
    else:
        rad = np.r_[np.linspace(0, P.pad_radius - 1.5, 30), P.pad_radius,
                    np.geomspace(P.pad_radius + 2, half_extent, 22)]
        th = np.linspace(0, 2 * np.pi, 145)
        RR, TT = np.meshgrid(rad, th)
        GX, GY = RR * np.cos(TT), RR * np.sin(TT)
        rc = 0.5 * (RR[1:, 1:] + RR[:-1, :-1]); tc = 0.5 * (TT[1:, 1:] + TT[:-1, :-1])
        cx, cy = rc * np.cos(tc), rc * np.sin(tc)
    GZ = np.sqrt(Rp**2 - GX**2 - GY**2)
    rr = np.hypot(cx, cy)
    col = np.empty(cx.shape + (4,))
    col[:] = plt.matplotlib.colors.to_rgba(GROUND)
    col[rr < P.pad_radius] = grey
    col[(rr < P.pad_radius) & (rr > P.pad_radius - 1.5)] = white
    Hm = (rr < P.pad_radius) & ((((np.abs(np.abs(cx) - s_) < w / 2) & (np.abs(cy) < s_)))
                                 | ((np.abs(cx) < s_) & (np.abs(cy) < w / 2)))
    col[Hm] = white
    ax.plot_surface(GX, GY, GZ, facecolors=col, linewidth=0, shade=False, axlim_clip=True,
                    rcount=GX.shape[0], ccount=GX.shape[1])


def panel_follow_3d(ax, ep, half=30.0, title="follow camera (true scale, z = altitude)",
                    elev=15.0, spin=0.25, ground_extent=400, ground_n=161, ticks=True):
    """A true-scale 3D camera that tracks the rocket and slowly orbits it."""
    Rp = P.R_p
    r = ep["r"]
    _style3d(ax)
    _ground_and_pad(ax, ground_extent, ground_n)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("altitude [m]")
    ax.zaxis.set_major_formatter(lambda v, _: f"{v - Rp:.0f}")
    ax.set_title(title, color="#dddddd", fontsize=10)
    if not ticks:
        ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_xlabel(""); ax.set_ylabel("")
    trail, = ax.plot([], [], [], color=TRAIL, lw=1.2, axlim_clip=True)
    coll = [None, None]

    def update(j, i):
        pos, q, bb = r[j], ep["q"][j], ep["b"][j]
        for c in coll:
            if c is not None:
                c.remove()
        polys, cols = world_faces(pos, q, MESH)
        coll[0] = Poly3DCollection(polys, facecolors=cols, linewidths=0, axlim_clip=True)
        ax.add_collection3d(coll[0])
        pf = plume_mesh(ep["thr"][j], ep["t"][j])
        if pf:
            pp, pc = world_faces(pos, q, pf, shade=False)
            coll[1] = Poly3DCollection(pp, facecolors=pc, linewidths=0, alpha=0.55, axlim_clip=True)
            ax.add_collection3d(coll[1])
        else:
            coll[1] = None
        trail.set_data_3d(r[: j + 1, 0], r[: j + 1, 1], r[: j + 1, 2])
        c = pos + 0.5 * P.length * bb
        c[2] = max(c[2], Rp + 0.8 * half)
        ax.set_xlim(c[0] - half, c[0] + half); ax.set_ylim(c[1] - half, c[1] + half)
        ax.set_zlim(c[2] - half, c[2] + half)
        ax.view_init(elev=elev, azim=-60 + spin * i)
    return update


# ----------------------------------------------------------------------
# Onboard camera: a small ray tracer
# ----------------------------------------------------------------------

# camera bolted to the side of the body, 9 m up, looking down past the engine,
# tipped 25 deg away from the body so the plume and the ground share the frame
CAM_POS_B = np.array([1.45, 0.0, 9.0])
_tilt = np.radians(25.0)
CAM_F_B = np.array([np.sin(_tilt), 0.0, -np.cos(_tilt)])   # forward
CAM_U_B = np.array([np.cos(_tilt), 0.0, np.sin(_tilt)])    # image up: away from the body
CAM_R_B = np.cross(CAM_F_B, CAM_U_B)                      # image right


def _terrain(Pw, foot):
    """Procedural surface brightness at world points Pw (n,3), with detail
    that fades out where a pixel covers more ground than the wavelength."""
    rng = np.random.default_rng(42)
    val = np.zeros(len(Pw))
    for lam, amp in ((3000, 0.22), (900, 0.18), (250, 0.14), (70, 0.12), (20, 0.10), (6, 0.08), (2, 0.06)):
        w = np.clip(lam / (6.0 * np.maximum(foot, 1e-6)) - 0.5, 0.0, 1.0)
        for _ in range(6):
            k = rng.normal(size=3); k /= np.linalg.norm(k)
            val += 0.7 * amp * w * np.sin(2 * np.pi * (Pw @ k) / lam + rng.uniform(0, 2 * np.pi))
    return val


def _pad_mask(Pw):
    """Pad colouring from local pad coordinates (x, y) near the top of the planet."""
    x, y = Pw[:, 0], Pw[:, 1]
    rr = np.hypot(x, y)
    on = (rr < P.pad_radius) & (Pw[:, 2] > 0)
    ring = on & (rr > P.pad_radius - 1.5)
    s_ = 0.45 * P.pad_radius; wdt = 1.6
    H = on & (((np.abs(np.abs(x) - s_) < wdt / 2) & (np.abs(y) < s_)) | ((np.abs(x) < s_) & (np.abs(y) < wdt / 2)))
    return on, ring | H


STAR_DIRS = (lambda d: d / np.linalg.norm(d, axis=1, keepdims=True))(np.random.default_rng(9).normal(size=(900, 3)))
STAR_BRIGHT = np.random.default_rng(10).uniform(0.35, 1.0, 900)


def onboard_image(pos, q, W=256, H=192, hfov_deg=100.0):
    """Ray-traced RGB image (H, W, 3) from the onboard camera."""
    Rp = P.R_p
    rot = lambda v: R.q_rotate(q[None], v[None])[0]
    C = pos + rot(CAM_POS_B)
    f, u, rgt = rot(CAM_F_B), rot(CAM_U_B), rot(CAM_R_B)
    tx = np.tan(np.radians(hfov_deg) / 2); ty = tx * H / W
    px = np.linspace(-1, 1, W) * tx; py = np.linspace(1, -1, H) * ty
    PX, PY = np.meshgrid(px, py)
    D = f + PX[..., None] * rgt + PY[..., None] * u
    D = D.reshape(-1, 3); D /= np.linalg.norm(D, axis=1, keepdims=True)

    img = np.zeros((H * W, 3))
    b = D @ C; c = C @ C - Rp**2
    disc = b * b - c
    t = -b - np.sqrt(np.maximum(disc, 0.0))
    hit = (disc >= 0) & (t > 0)
    if hit.any():
        Pw = C + t[hit, None] * D[hit]
        n = Pw / Rp
        foot = t[hit] * (2 * tx / W)
        lam = 0.18 + 0.82 * np.clip(n @ SUN, 0.0, 1.0)
        tex = _terrain(Pw, foot)
        base = np.array(plt.matplotlib.colors.to_rgb(GROUND))
        col = base[None] * (1.0 + tex)[:, None]
        on, mark = _pad_mask(Pw)
        col[on] = [0.45, 0.45, 0.47]
        col[mark] = [0.95, 0.95, 0.95]
        img[hit] = np.clip(col * lam[:, None], 0, 1)
    # stars: project directions, draw where the ray misses the planet
    sd = STAR_DIRS[(STAR_DIRS @ f) > 0.2]
    sb = STAR_BRIGHT[(STAR_DIRS @ f) > 0.2]
    if len(sd):
        dz = sd @ f
        ix = ((sd @ rgt) / dz / tx * 0.5 + 0.5) * (W - 1)
        iy = (0.5 - (sd @ u) / dz / ty * 0.5) * (H - 1)
        ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        idx = iy[ok].astype(int) * W + ix[ok].astype(int)
        free = ~hit[idx]
        img[idx[free]] = np.maximum(img[idx[free]], sb[ok][free, None])
    return img.reshape(H, W, 3)


def _project_body(verts_b, W, H, tx, ty):
    """Project body-frame points into onboard-camera pixel coordinates."""
    rel = verts_b - CAM_POS_B
    zf = rel @ CAM_F_B
    x = rel @ CAM_R_B / np.maximum(zf, 1e-6); y = rel @ CAM_U_B / np.maximum(zf, 1e-6)
    return np.c_[(x / tx * 0.5 + 0.5) * (W - 1), (0.5 - y / ty * 0.5) * (H - 1)], zf


def _hull(pts):
    """Convex hull of 2D points (monotone chain)."""
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0: lo.pop()
        lo.append(p)
    for p in pts[::-1]:
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0: up.pop()
        up.append(p)
    return np.array(lo[:-1] + up[:-1])


def panel_onboard(ax, ep, W=256, H=192, hfov_deg=100.0):
    _style2d(ax); ax.set_xticks([]); ax.set_yticks([])
    tx = np.tan(np.radians(hfov_deg) / 2); ty = tx * H / W
    im = ax.imshow(np.zeros((H, W, 3)), extent=(-0.5, W - 0.5, H - 0.5, -0.5), interpolation="bilinear")
    ax.set_xlim(-0.5, W - 0.5); ax.set_ylim(H - 0.5, -0.5)
    ax.set_title("onboard camera (on the side of the rocket, looking down)", color="#dddddd", fontsize=10)

    # the rocket's own hardware, fixed in the frame: body, band, fins, legs, bell
    hw = []
    for v, part in MESH:
        if part in ("nose",):
            continue
        xy, zf = _project_body(v, W, H, tx, ty)
        if (zf < 0.25).any():
            continue
        n_b = np.cross(v[1] - v[0], v[2] - v[0])
        cen = v.mean(0)
        if np.linalg.norm(n_b) > 0 and (n_b @ (cen - np.r_[0, 0, cen[2]])) < 0:
            n_b = -n_b
        facing = (n_b @ (CAM_POS_B - cen)) > 0 or part in ("fin", "leg")
        if not facing:
            continue
        hw.append((zf.mean(), xy, part, n_b))
    hw.sort(key=lambda a: -a[0])                       # painter's order: far first
    hw_patches = []
    for _, xy, part, n_b in hw:
        p = Polygon(xy, closed=True, lw=0.2, edgecolor="#00000055", zorder=5)
        ax.add_patch(p); hw_patches.append((p, part, n_b))
    plume = [Polygon(np.zeros((3, 2)), closed=True, lw=0, alpha=a, color=c, zorder=4)
             for c, a in (("#ff7a1a", 0.55), ("#ffb347", 0.6), ("#fff3b0", 0.8))]
    for p in plume:
        ax.add_patch(p)
    rec = ax.text(0.02, 0.04, "", transform=ax.transAxes, color="#ff4d4d", fontsize=8, family="monospace")

    def update(j, i):
        pos, q = ep["r"][j], ep["q"][j]
        im.set_data(onboard_image(pos, q, W, H, hfov_deg))
        for p, part, n_b in hw_patches:                 # light the hardware by the real sun
            n_w = R.q_rotate(q[None], n_b[None] / max(np.linalg.norm(n_b), 1e-9))[0]
            p.set_facecolor(_shade(PART_COLOR[part], n_w))
        thr, t = ep["thr"][j], ep["t"][j]
        if thr > 0.02:
            L = (3.0 + 13.0 * thr) * (1.0 + 0.12 * np.sin(37.0 * t) + 0.06 * np.sin(91.0 * t))
            ang = np.linspace(0, 2 * np.pi, 24)
            for p, (r0, r1, z0, z1) in zip(plume, ((0.75, 1.5, Z_BELL, Z_BELL - L),
                                                   (0.7, 1.0, Z_BELL, Z_BELL - 0.5 * L),
                                                   (0.45, 0.2, Z_BELL, Z_BELL - 0.3 * L))):
                ring0 = np.c_[r0 * np.cos(ang), r0 * np.sin(ang), np.full(24, z0)]
                ring1 = np.c_[r1 * np.cos(ang), r1 * np.sin(ang), np.full(24, z1)]
                xy, _ = _project_body(np.r_[ring0, ring1], W, H, tx, ty)
                p.set_xy(_hull(xy)); p.set_visible(True)
        else:
            for p in plume:
                p.set_visible(False)
        rec.set_text("REC " + ("●" if (i // 4) % 2 == 0 else " "))
    return update


# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------

def _figure(fn_list, layout, figsize, ep, interval, projections, wspace=0.15, hspace=0.18, stride=1,
            bottom=0.11, top=0.95, header=None, verdict=None, hold=12):
    frames = frame_schedule(ep, hold=hold)
    body, hold_f = frames[:-hold], frames[-hold:]
    if stride > 1:                      # thin the flight frames, keep the final hold
        body = body[::stride] + ([body[-1]] if body[-1] != body[::stride][-1] else [])
        hold_f = hold_f[: max(1, hold // stride)]
    frames = body + hold_f
    ep["n_flight"] = len(body)
    fig = plt.figure(figsize=figsize, facecolor=BG)
    fuel_h = 0.2 / figsize[1]            # a 0.2 inch tall gauge
    rng = np.random.default_rng(3)
    updates = []
    for k, (fn, proj) in enumerate(zip(fn_list, projections)):
        ax = fig.add_subplot(*layout, k + 1, projection=proj)
        updates.append(fn(ax, ep, rng) if fn in (panel_planet_2d, panel_chase_2d) else fn(ax, ep))
    hud = fig.text(0.5, 0.012 + fuel_h + 0.012, "", color="#e0e0e0", ha="center", va="bottom",
                   family="monospace", fontsize=9)
    fuel_update = add_fuel_bar(fig, [0.34, 0.012, 0.32, fuel_h], P.m_fuel0)
    if header:
        fig.text(0.5, 0.985, header, color="#ffffff", ha="center", va="top", fontsize=12.5, weight="bold",
                 linespacing=1.5)
    vtxt = None
    if verdict:
        text, good = verdict
        vtxt = fig.text(0.5, 0.74, text, color="#7dff8a" if good else "#ff5a5a", ha="center", va="center",
                        fontsize=22, weight="bold", visible=False,
                        bbox=dict(boxstyle="round,pad=0.5", fc="#0b0d17dd", ec="#7dff8a" if good else "#ff5a5a", lw=2))

    def update(i):
        j = frames[i]
        for u in updates:
            u(j, i)
        hud.set_text(_hud(ep, j))
        fuel_update(ep["mf"][j], ep["thr"][j] if i < ep["n_flight"] else 0.0)
        if vtxt is not None:
            vtxt.set_visible(i >= ep["n_flight"] + 2)
        return ()

    fig.subplots_adjust(left=0.04, right=0.98, bottom=bottom, top=top, wspace=wspace, hspace=hspace)
    return fig, FuncAnimation(fig, update, frames=len(frames), interval=interval, blit=False)


def animate_2d(traj, k=0, interval=90, stride=1):
    ep = _episode(traj, k)
    return _figure([panel_planet_2d, panel_chase_2d], (1, 2), (11, 5.8), ep, interval, (None, None),
                   stride=stride, bottom=0.19, wspace=0.18)


def animate_3d(traj, k=0, interval=90, stride=1):
    ep = _episode(traj, k)
    return _figure([panel_globe_3d, panel_follow_3d], (1, 2), (11, 5.6), ep, interval, ("3d", "3d"),
                   wspace=0.0, stride=stride, bottom=0.13)


def verdict_text(out, k, par=P):
    """One-line result for episode k of a rollout, and whether it was a landing."""
    d, sp, tl, wm = out["dist"][k], out["speed"][k], np.degrees(out["tilt"][k]), out["wmag"][k]
    if out["landed"][k]:
        return f"LANDED  ({sp:.1f} m/s, {d:.1f} m from centre)", True
    if out["outcome"][k] == 0:
        return f"OUT OF TIME  ({max(R.altitude(out['state'].r)[k], 0):.0f} m up)", False
    if out["outcome"][k] == 2:
        return "FLEW AWAY", False
    if sp > 2 * par.v_safe:
        miss = "" if d < par.pad_radius else (f", {d/1000:.1f} km from the pad" if d >= 1000 else f", {d:.0f} m from the pad")
        return f"CRASHED at {sp:.0f} m/s" + (f", {tl:.0f} deg off vertical" if tl > 10 else "") + miss, False
    why = []
    if sp >= par.v_safe: why.append(f"too fast ({sp:.1f} m/s)")
    if tl >= np.degrees(par.tilt_safe): why.append(f"tipped {tl:.0f} deg")
    if d >= par.pad_radius: why.append(f"missed the pad by {d - par.pad_radius:.0f} m")
    if wm >= par.w_safe: why.append("spinning")
    return "FAILED: " + ", ".join(why), False


def animate_progress(traj, k, out, header, interval=70, stride=1):
    """Planet view + chase camera for one training snapshot, with a header,
    a verdict at the end, and an explosion for hard impacts."""
    ep = _episode(traj, k)
    text, good = verdict_text(out, k)
    ep["crash"] = (out["outcome"][k] == 1) and (out["speed"][k] > 2 * P.v_safe)
    return _figure([panel_planet_2d, panel_chase_2d], (1, 2), (11, 6.2), ep, interval, (None, None),
                   stride=stride, bottom=0.18, top=0.83, wspace=0.18, header=header, verdict=(text, good), hold=20)


def panel_closeup_3d(ax, ep):
    return panel_follow_3d(ax, ep, half=11.0, title="close-up camera (orbiting, true scale)",
                           elev=8.0, spin=1.2, ground_extent=40, ground_n=161, ticks=False)


def animate_multicam(traj, k=0, interval=90, stride=1):
    ep = _episode(traj, k)
    return _figure([panel_planet_2d, panel_chase_2d, panel_closeup_3d, panel_onboard], (2, 2), (12, 10.2),
                   ep, interval, (None, None, "3d", None), wspace=0.12, hspace=0.26, stride=stride)


# ----------------------------------------------------------------------
# Planet colours (the mission uses a blue planet A and a grey planet B)
# ----------------------------------------------------------------------

PLANETS = {"A": ("#3b74c4", "#8fb6ec"), "B": ("#9a9a9a", "#d0d0d0"), "orange": ("#b5764a", "#d9a27a")}


def set_planet(which):
    """Colour every planet drawn from now on (2D views, 3D ground, onboard camera)."""
    global GROUND, RIM
    GROUND, RIM = PLANETS[which]
