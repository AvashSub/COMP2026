"""Animations of one launch to orbit, in the same style as the landing.

* animate_orbit_multicam : planet view + chase camera + close-up camera + onboard camera
* animate_orbit_2d       : planet view + chase camera
* animate_orbit_3d       : the planet as a sphere + close-up camera

An episode is the 200 s control window followed by one full revolution with
the engine off, integrated with the same rigid-body step. Seeing the rocket
come back round to where it started is the visual version of the orbit check.
The rocket model, the onboard ray tracer and the fuel gauge are shared with
the landing animations (animate3d).
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import rocket3d as R
import rocket_orbit as O
import animate3d as A3
from animate3d import (BG, GROUND, TRAIL, MESH, Rocket2D, Burst, plume_mesh, world_faces,
                       _style2d, _style3d, _ground_and_pad, panel_onboard, add_fuel_bar)

P = O.P
ORBIT_COL = "#7dff8a"


# ----------------------------------------------------------------------
# Episode: the control window, then one revolution with the engine off
# ----------------------------------------------------------------------

def orbit_episode(traj, k, coast_s=None, par=P):
    """Arrays for env k: the recorded window plus an engine-off coast.

    The coast uses the simulator's own step (throttle 0), so attitude keeps
    turning at whatever rate the rocket had at engine cut-off."""
    t, r, v, q, w, mf = (traj[x][:, k] if x != "t" else traj["t"] for x in ("t", "r", "v", "q", "w", "mf"))
    spin_end = float(np.linalg.norm(w[-1]))          # body rate at the end of the window
    thr = traj["thr"][:, k]
    h = np.linalg.norm(r, axis=1) - par.R_p
    lifted = np.argmax(h > 1.0) if (h > 1.0).any() else len(h)
    hit = np.nonzero((h <= 0) & (np.arange(len(h)) > lifted))[0]
    end = int(hit[0]) if len(hit) else len(h) - 1
    t, r, v, q, w, mf, thr = (a[: end + 1] for a in (t, r, v, q, w, mf, thr))
    n_win = len(t)
    crashed = len(hit) > 0
    if not crashed:
        eps, e, hp, ha = O.elements(r[-1:], v[-1:], par)
        if coast_s is None:
            if eps[0] < 0:
                a = -par.GM / (2 * eps[0]); coast_s = 1.02 * 2 * np.pi * np.sqrt(a**3 / par.GM)
            else:
                coast_s = 300.0
        coast_s = min(coast_s, 900.0)
        s = O.OState(r[-1:].copy(), v[-1:].copy(), q[-1:].copy(), w[-1:].copy(), mf[-1:].copy())
        s.lifted[:] = True
        cr, cv, cq, cmf = [], [], [], []
        for _ in range(int(coast_s / par.dt)):
            R.step(s, np.zeros((1, 3)), par)
            cr.append(s.r[0].copy()); cv.append(s.v[0].copy()); cq.append(s.q[0].copy()); cmf.append(s.mf[0])
            if R.altitude(s.r, par)[0] <= 0:
                crashed = True
                break
        nc = len(cr)
        t = np.r_[t, t[-1] + par.dt * np.arange(1, nc + 1)]
        r = np.r_[r, np.array(cr)]; v = np.r_[v, np.array(cv)]; q = np.r_[q, np.array(cq)]
        mf = np.r_[mf, np.array(cmf)]; thr = np.r_[thr, np.zeros(nc)]
    h = np.linalg.norm(r, axis=1) - par.R_p
    eps, e, hp, ha = O.elements(r, v, par)
    return dict(t=t, r=r, v=v, q=q, thr=thr, mf=mf, h=h, b=R.q_body_axis(q), bx=R.q_body_x(q),
                e=e, hp=hp, ha=ha, n_win=n_win, crash=crashed, end=len(t) - 1, spin_end=spin_end)


def frame_schedule(ep, hold=14):
    """0.25 s frames for lift-off, 1 s during the ascent, 4 s in the coast."""
    t, n_win = ep["t"], ep["n_win"]
    frames, last = [0], t[0]
    for i in range(1, len(t)):
        gap = 0.25 if t[i] < 12 else (1.0 if i < n_win else 4.0)
        if t[i] - last >= gap - 1e-9:
            frames.append(i); last = t[i]
    if frames[-1] != len(t) - 1:
        frames.append(len(t) - 1)
    return frames + [len(t) - 1] * hold


def _plane_coords(ep):
    """Positions in the target plane (x across, z up), with the small
    cross-track offset folded into the radius so altitude stays exact."""
    r = ep["r"]
    rad = np.linalg.norm(r, axis=1)
    X = r[:, 0]
    Z = np.sign(r[:, 2] + 1e-9) * np.sqrt(np.maximum(rad**2 - X**2, 0.0))
    u3 = r / rad[:, None]
    ex = np.array([1.0, 0.0, 0.0])
    t3 = ex[None] - np.sum(ex[None] * u3, 1, keepdims=True) * u3
    t3 /= np.maximum(np.linalg.norm(t3, axis=1, keepdims=True), 1e-12)
    bu, bt = np.sum(ep["b"] * u3, 1), np.sum(ep["b"] * t3, 1)
    u2 = np.c_[X, Z] / rad[:, None]
    t2 = np.c_[u2[:, 1], -u2[:, 0]]
    b2 = bt[:, None] * t2 + bu[:, None] * u2
    b2 /= np.maximum(np.linalg.norm(b2, axis=1, keepdims=True), 1e-9)
    return X, Z, b2[:, 0], b2[:, 1]


# ----------------------------------------------------------------------
# Panels
# ----------------------------------------------------------------------

def panel_planet_2d(ax, ep, rng, scale=160.0):
    Rp = P.R_p
    X, Z, BX, BZ = _plane_coords(ep)
    _style2d(ax)
    lim = 1.55 * Rp
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    sx, sy = rng.uniform(-lim, lim, 200), rng.uniform(-lim, lim, 200)
    keep = np.hypot(sx, sy) > Rp * 1.02
    ax.scatter(sx[keep], sy[keep], s=rng.uniform(0.3, 3, keep.sum()), color="white", alpha=0.6, lw=0)
    ax.add_patch(Circle((0, 0), Rp, color=A3.GROUND, zorder=1))
    ax.add_patch(Circle((0, 0), Rp, fill=False, color=A3.RIM, lw=1, zorder=2))
    ax.add_patch(Circle((0, 0), P.r_target, fill=False, color=ORBIT_COL, lw=0.8, ls="--", alpha=0.6, zorder=2))
    ax.text(0.71 * P.r_target, -0.71 * P.r_target - 0.07 * Rp, "target orbit (3 km)", color=ORBIT_COL,
            fontsize=8, alpha=0.8, ha="left")
    ax.plot([0], [Rp], marker="v", color="#ffffff", ms=7, zorder=5)
    ax.annotate("pad", (0, Rp), (-0.35 * Rp, Rp * 1.12), color="#dddddd", fontsize=8,
                arrowprops=dict(arrowstyle="-", color="#888888", lw=0.7))
    ax.set_title(f"planet view (rocket drawn {scale:.0f}x size)", color="#dddddd", fontsize=10)
    km = lambda v, _: f"{v/1000:.0f}"
    ax.xaxis.set_major_formatter(km); ax.yaxis.set_major_formatter(km)
    ax.set_xlabel("x [km]", color="#cccccc"); ax.set_ylabel("z [km]", color="#cccccc")
    trail_b, = ax.plot([], [], color=TRAIL, lw=1.5, zorder=4)            # powered window
    trail_c, = ax.plot([], [], color=ORBIT_COL, lw=1.3, zorder=4)        # engine-off coast
    rk = Rocket2D(ax)
    burst = Burst(ax)
    nw = ep["n_win"]

    def update(j, i):
        trail_b.set_data(X[: min(j, nw - 1) + 1], Z[: min(j, nw - 1) + 1])
        trail_c.set_data(X[nw - 1: j + 1], Z[nw - 1: j + 1]) if j >= nw else trail_c.set_data([], [])
        rk.update(X[j], Z[j], BX[j], BZ[j], scale, ep["thr"][j], ep["t"][j])
        boom = ep["crash"] and i >= ep.get("n_flight", 1 << 30)
        rk.set_visible(not boom)
        burst.update(X[j], Z[j], 1400.0 * min(1.0, 0.35 + 0.15 * (i - ep.get("n_flight", 0))), boom)
    return update


def panel_chase_2d(ax, ep, rng):
    """Zooming chase camera in the target plane: 40 m wide on the pad,
    a few km wide in orbit, with the planet's curved surface below."""
    Rp = P.R_p
    X, Z, BX, BZ = _plane_coords(ep)
    _style2d(ax)
    ax.add_patch(Circle((0, 0), Rp, color=A3.GROUND, zorder=1))
    th = np.linspace(-P.pad_radius / Rp, P.pad_radius / Rp, 30)
    ax.plot(Rp * np.sin(th), Rp * np.cos(th) + 0.3, color="#9a9a9a", lw=4, zorder=3, solid_capstyle="butt")
    for sgn in (-1, 1):
        ax.plot([sgn * P.pad_radius] * 2, [Rp, Rp + 3], color="#ff5a5a", lw=1.5, zorder=3)
    sx2, sy2 = rng.uniform(-1, 1, 140), rng.uniform(-1, 1, 140)
    stars = ax.scatter([], [], s=1.2, color="white", alpha=0.5, lw=0, zorder=0)
    trail, = ax.plot([], [], color=TRAIL, lw=1.2, zorder=4)
    title = ax.set_title("", color="#dddddd", fontsize=10)
    ax.set_xlabel("x [m]", color="#cccccc"); ax.set_ylabel("z [m]", color="#cccccc")
    rk = Rocket2D(ax)
    burst = Burst(ax)
    nw = ep["n_win"]

    def update(j, i):
        x, z, bx, bz = X[j], Z[j], BX[j], BZ[j]
        alt = max(ep["h"][j], 0.0)
        half = float(np.clip(1.1 * alt + 30.0, 40.0, 3600.0))
        rad = np.hypot(x, z)
        ux, uz = x / rad, z / rad
        # keep the ground in view near the surface: centre above the rocket along local up
        lift = max(0.0, 0.75 * half - 5 - alt) if alt < half else 0.0
        cx, cz = x + ux * (lift + 0.5 * P.length * 0), z + uz * (lift + 0.5 * P.length * 0)
        ax.set_xlim(cx - half, cx + half); ax.set_ylim(cz - half, cz + half)
        scale = 0.14 * half / P.length
        scale = 1.0 if scale < 1.5 else scale
        rk.update(x, z, bx, bz, scale, ep["thr"][j], ep["t"][j])
        boom = ep["crash"] and i >= ep.get("n_flight", 1 << 30)
        rk.set_visible(not boom)
        burst.update(x, z, 0.45 * half * min(1.0, 0.35 + 0.15 * (i - ep.get("n_flight", 0))), boom)
        j0 = max(0, j - (400 if j >= nw else 10**9))
        trail.set_data(X[j0: j + 1], Z[j0: j + 1])
        stars.set_offsets(np.c_[cx + sx2 * half, cz + sy2 * half])
        title.set_text("chase camera (true scale)" if scale <= 1.0 + 1e-9
                       else f"chase camera (rocket drawn {scale:.0f}x size)")
    return update


def panel_closeup_3d(ax, ep, half=11.0, elev=8.0, spin=1.2):
    """True-scale camera ~10 m from the rocket, slowly circling it. Near the
    pad the camera keeps the ground in frame; in orbit there is only the rocket."""
    Rp = P.R_p
    r = ep["r"]
    _style3d(ax)
    _ground_and_pad(ax, 40, 161)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
    ax.set_title("close-up camera (orbiting, true scale)", color="#dddddd", fontsize=10)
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
        j0 = max(0, j - 60)
        trail.set_data_3d(r[j0: j + 1, 0], r[j0: j + 1, 1], r[j0: j + 1, 2])
        u = pos / np.linalg.norm(pos)
        c = pos + 0.5 * P.length * bb
        alt_c = np.linalg.norm(c) - Rp
        if alt_c < 0.8 * half:
            c = c + (0.8 * half - alt_c) * u
        ax.set_xlim(c[0] - half, c[0] + half); ax.set_ylim(c[1] - half, c[1] + half)
        ax.set_zlim(c[2] - half, c[2] + half)
        ax.view_init(elev=elev, azim=-60 + spin * i)
    return update


def panel_globe_3d(ax, ep, scale=150.0):
    Rp = P.R_p
    r = ep["r"]
    _style3d(ax)
    uu, vv = np.meshgrid(np.linspace(0, 2 * np.pi, 48), np.linspace(0, np.pi, 24))
    ax.plot_surface(Rp * np.cos(uu) * np.sin(vv), Rp * np.sin(uu) * np.sin(vv), Rp * np.cos(vv),
                    color=A3.GROUND, alpha=0.85, linewidth=0, shade=True)
    lim = 1.35 * Rp
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    a = np.linspace(0, 2 * np.pi, 200)
    ax.plot(P.r_target * np.sin(a), 0 * a, P.r_target * np.cos(a), color=ORBIT_COL, lw=0.8, ls="--", alpha=0.6)
    ax.plot([0], [0], [Rp * 1.01], "v", color="white", ms=6)
    ax.set_title(f"planet view (rocket drawn {scale:.0f}x size)", color="#dddddd", fontsize=10)
    ax.view_init(elev=18, azim=-70)
    trail, = ax.plot([], [], [], color=TRAIL, lw=1.5)
    trail_c, = ax.plot([], [], [], color=ORBIT_COL, lw=1.3)
    coll = [None]
    nw = ep["n_win"]

    def update(j, i):
        jb = min(j, nw - 1)
        trail.set_data_3d(r[: jb + 1, 0], r[: jb + 1, 1], r[: jb + 1, 2])
        if j >= nw:
            trail_c.set_data_3d(r[nw - 1: j + 1, 0], r[nw - 1: j + 1, 1], r[nw - 1: j + 1, 2])
        if coll[0] is not None:
            coll[0].remove()
        faces = [f for f in MESH if f[1] in ("body", "nose", "fin")] + plume_mesh(ep["thr"][j], ep["t"][j], 8)
        polys, cols = world_faces(r[j], ep["q"][j], faces, scale=scale)
        coll[0] = Poly3DCollection(polys, facecolors=cols, linewidths=0)
        ax.add_collection3d(coll[0])
    return update


# ----------------------------------------------------------------------
# Readouts and figures
# ----------------------------------------------------------------------

def _hud(ep, j):
    u = ep["r"][j] / np.linalg.norm(ep["r"][j])
    tilt = np.degrees(np.arccos(np.clip(ep["b"][j] @ u, -1, 1)))
    ha = ep["ha"][j]
    ha_s = f"{ha/1000:5.2f} km" if np.isfinite(ha) and ha < 99000 else "  esc  "
    hp = ep["hp"][j]
    hp_s = f"{hp/1000:5.2f} km" if hp > -P.R_p + 1 else " -12.0 km"
    phase = "AFTER THE WINDOW, ENGINE OFF" if j >= ep["n_win"] else "CONTROL WINDOW (200 s)"
    return (f"{phase:28s} t={ep['t'][j]:6.1f} s   alt={max(ep['h'][j], 0):7.1f} m   "
            f"speed={np.linalg.norm(ep['v'][j]):6.1f} m/s   nose from vertical={tilt:5.1f} deg   "
            f"throttle={100*ep['thr'][j]:3.0f}%\n"
            f"orbit through this point:  perigee={hp_s}   apogee={ha_s}   e={min(ep['e'][j], 9.99):5.3f}   "
            f"target 3.00 km circle (band 2-4 km)")


def verdict_text(ep, par=P):
    """One-line result for the episode, from the end of the powered window."""
    j = ep["n_win"] - 1
    if ep["h"][: ep["n_win"]].max() < 1.0:
        return "NEVER LEFT THE PAD", False
    if ep["crash"] and ep["end"] < ep["n_win"]:
        return "CRASHED", False
    hp, ha, e = ep["hp"][j], ep["ha"][j], ep["e"][j]
    r0 = ep["r"][j]
    ok = (hp >= par.h_peri_min) and (ha <= par.h_apo_max)
    if ep["crash"]:
        return f"SUB-ORBITAL: fell back after the window (perigee {hp/1000:.1f} km)", False
    if not np.isfinite(ha) or ha > 20000:
        return "ESCAPED / far too high", False
    after = np.linalg.norm(ep["r"][ep["end"]] - r0)
    msg = f"{hp/1000:.2f} x {ha/1000:.2f} km, e = {e:.3f}"
    if ok and ep["spin_end"] > par.w_max:
        return f"IN ORBIT BUT SPINNING ({ep['spin_end']:.2f} rad/s)", False
    if ok:
        return f"IN ORBIT  {msg}", True
    return f"OUTSIDE THE BAND  {msg}", False


def _figure(fn_list, layout, figsize, ep, interval, projections, wspace=0.15, hspace=0.18, stride=1,
            bottom=0.12, top=0.95, header=None, verdict=True, hold=14):
    frames = frame_schedule(ep, hold=hold)
    body, hold_f = frames[:-hold], frames[-hold:]
    if stride > 1:
        body = body[::stride] + ([body[-1]] if body[-1] != body[::stride][-1] else [])
        hold_f = hold_f[: max(1, hold // stride)]
    frames = body + hold_f
    ep["n_flight"] = len(body)
    fig = plt.figure(figsize=figsize, facecolor=BG)
    fuel_h = 0.2 / figsize[1]
    rng = np.random.default_rng(3)
    updates = []
    for k, (fn, proj) in enumerate(zip(fn_list, projections)):
        ax = fig.add_subplot(*layout, k + 1, projection=proj)
        updates.append(fn(ax, ep, rng) if fn in (panel_planet_2d, panel_chase_2d) else fn(ax, ep))
    hud = fig.text(0.5, 0.012 + fuel_h + 0.012, "", color="#e0e0e0", ha="center", va="bottom",
                   family="monospace", fontsize=8.5, linespacing=1.5)
    fuel_update = add_fuel_bar(fig, [0.34, 0.012, 0.32, fuel_h], P.m_fuel0)
    if header:
        fig.text(0.5, 0.985, header, color="#ffffff", ha="center", va="top", fontsize=12.5, weight="bold",
                 linespacing=1.5)
    vtxt = None
    if verdict:
        text, good = verdict_text(ep)
        vtxt = fig.text(0.5, 0.5 if layout == (2, 2) else 0.74, text, color="#7dff8a" if good else "#ff5a5a",
                        ha="center", va="center", fontsize=20, weight="bold", visible=False,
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


def animate_orbit_multicam(traj, k=0, interval=90, stride=1, header=None):
    ep = orbit_episode(traj, k)
    return _figure([panel_planet_2d, panel_chase_2d, panel_closeup_3d, panel_onboard], (2, 2), (12, 10.6),
                   ep, interval, (None, None, "3d", None), wspace=0.12, hspace=0.26, stride=stride,
                   bottom=0.1, header=header, top=0.95 if header is None else 0.9)


def animate_orbit_2d(traj, k=0, interval=90, stride=1, header=None):
    ep = orbit_episode(traj, k)
    return _figure([panel_planet_2d, panel_chase_2d], (1, 2), (11, 6.4), ep, interval, (None, None),
                   stride=stride, bottom=0.2, wspace=0.18, header=header,
                   top=0.95 if header is None else 0.83)


def animate_orbit_3d(traj, k=0, interval=90, stride=1):
    ep = orbit_episode(traj, k)
    return _figure([panel_globe_3d, panel_closeup_3d], (1, 2), (11, 6.0), ep, interval, ("3d", "3d"),
                   wspace=0.0, stride=stride, bottom=0.15)
