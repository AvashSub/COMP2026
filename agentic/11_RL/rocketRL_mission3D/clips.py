"""Two-camera clips (map + chase) for one episode of the departure or the
arrival training, used for the 'watch it learn' progressions."""

import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle, FancyArrow

import os as _os
_here = _os.path.dirname(_os.path.abspath(__file__))
for _p in (_here, _os.path.dirname(_here)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import rocket3d as R                     # noqa: E402
import world as W                        # noqa: E402
import depart as D                       # noqa: E402
from animate3d import BG, GROUND, TRAIL, Rocket2D, Burst, _style2d, add_fuel_bar   # noqa: E402
import animate_orbit as AO               # noqa: E402
import animate3d as A3                   # noqa: E402


def _xz(r, b=None):
    rad = np.linalg.norm(r, axis=-1)
    X = r[..., 0]
    Z = np.sign(r[..., 2] + 1e-9) * np.sqrt(np.maximum(rad**2 - X**2, 0.0))
    if b is None:
        return X, Z
    bb = np.stack([b[..., 0], b[..., 2]], -1)
    bb /= np.maximum(np.linalg.norm(bb, axis=-1, keepdims=True), 1e-9)
    return X, Z, bb


def panel_map(ax, ep, rng, planet_col=None, min_ext=1.55, title="planet view", extras=None, zoom_with=True):
    Rp = W.R_P
    _style2d(ax)
    X, Z, BB = _xz(ep["r"], ep["b"])
    sx, sy = rng.uniform(0, 1, 200), rng.uniform(0, 1, 200)
    ax.scatter(sx, sy, s=rng.uniform(0.3, 2.5, 200), color="white", alpha=0.5, lw=0, transform=ax.transAxes, zorder=0)
    ax.add_patch(Circle((0, 0), Rp, color=planet_col or A3.GROUND, zorder=1))
    ax.plot([0], [Rp], marker="v", color="white", ms=6, zorder=5)
    if extras:
        extras(ax)
    trail, = ax.plot([], [], color=TRAIL, lw=1.4, zorder=4)
    rk = Rocket2D(ax, z=7)
    burst = Burst(ax)
    tt = ax.set_title("", color="#dddddd", fontsize=10)
    km = lambda v, _: f"{v/1000:.0f}"
    ax.xaxis.set_major_formatter(km); ax.yaxis.set_major_formatter(km)
    ax.set_xlabel("x [km]", color="#cccccc"); ax.set_ylabel("z [km]", color="#cccccc")
    ext_max = max(min_ext * Rp, 1.2 * np.max(np.linalg.norm(ep["r"], axis=1)))

    def update(j, i):
        rad = np.linalg.norm(ep["r"][j])
        ext = max(min_ext * Rp, 1.25 * rad) if zoom_with else ext_max
        ax.set_xlim(-ext, ext); ax.set_ylim(-ext, ext)
        trail.set_data(X[: j + 1], Z[: j + 1])
        scale = 160.0 * ext / (1.55 * Rp)
        rk.update(X[j], Z[j], BB[j, 0], BB[j, 1], scale, ep["thr"][j], ep["t"][j])
        boom = ep.get("crash", False) and i >= ep.get("n_flight", 1 << 30)
        rk.set_visible(not boom)
        burst.update(X[j], Z[j], 0.06 * ext * min(1.0, 0.35 + 0.15 * (i - ep.get("n_flight", 0))), boom)
        tt.set_text(f"{title} (rocket drawn {scale:,.0f}x size)")
    return update


def make_clip(ep, hud_fn, verdict, header, m_full, frames, map_kw, interval=67, hold=20):
    ep["n_flight"] = len(frames)
    frames = frames + [frames[-1]] * hold
    fig = plt.figure(figsize=(11, 6.6), facecolor=BG)
    rng = np.random.default_rng(3)
    ax1 = fig.add_subplot(1, 2, 1); ax2 = fig.add_subplot(1, 2, 2)
    ups = [panel_map(ax1, ep, rng, **map_kw), AO.panel_chase_2d(ax2, ep, rng)]
    fuel_h = 0.2 / 6.6
    hud = fig.text(0.5, 0.012 + fuel_h + 0.012, "", color="#e0e0e0", ha="center", va="bottom",
                   family="monospace", fontsize=8.5, linespacing=1.5)
    fuel = add_fuel_bar(fig, [0.34, 0.012, 0.32, fuel_h], m_full)
    fig.text(0.5, 0.985, header, color="white", ha="center", va="top", fontsize=12, weight="bold", linespacing=1.5)
    text, good = verdict
    vt = fig.text(0.5, 0.55, text, color="#7dff8a" if good else "#ff5a5a", ha="center", va="center", fontsize=17,
                  weight="bold", visible=False,
                  bbox=dict(boxstyle="round,pad=0.5", fc="#0b0d17dd", ec="#7dff8a" if good else "#ff5a5a", lw=2))

    def update(i):
        j = frames[i]
        for u in ups:
            u(j, i)
        hud.set_text(hud_fn(ep, j))
        fuel(ep["mf"][j], ep["thr"][j] if i < ep["n_flight"] else 0.0)
        vt.set_visible(i >= ep["n_flight"] + 2)
        return ()

    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.2, top=0.83, wspace=0.2)
    return fig, FuncAnimation(fig, update, frames=len(frames), interval=interval, blit=False)


# ----------------------------------------------------------------------
# Departure
# ----------------------------------------------------------------------

def departure_episode(traj, out, k, coast_s=700.0, dt=1.0):
    """The window as flown, then an engine-off coast so the escape shows."""
    t = traj["t"]; n = len(t)
    keys = ("r", "v", "q", "w", "mf")
    ep = {x: traj[x][:, k] for x in keys}
    ep["t"] = t.copy(); ep["thr"] = traj["thr"][:, k]
    st = out["state"]
    # cut at this rocket's deadline
    dl = st.deadline[k]
    m = t <= dl + 1e-9
    for x in keys + ("t", "thr"):
        ep[x] = ep[x][m]
    nw = len(ep["t"])
    s = R.State(ep["r"][-1:].copy(), ep["v"][-1:].copy(), ep["q"][-1:].copy(), ep["w"][-1:].copy(), ep["mf"][-1:].copy())
    par = R.Params(); par.dt = dt
    cr, cv, cq = [], [], []
    crashed = bool(out["crashed"][k])
    if not crashed:
        for _ in range(int(coast_s / dt)):
            R.step(s, np.zeros((1, 3)), par)
            cr.append(s.r[0].copy()); cv.append(s.v[0].copy()); cq.append(s.q[0].copy())
            if np.linalg.norm(s.r[0]) <= W.R_P:
                crashed = True
                break
    nc = len(cr)
    if nc:
        ep["t"] = np.r_[ep["t"], ep["t"][-1] + dt * np.arange(1, nc + 1)]
        ep["r"] = np.r_[ep["r"], np.array(cr)]; ep["v"] = np.r_[ep["v"], np.array(cv)]
        ep["q"] = np.r_[ep["q"], np.array(cq)]; ep["mf"] = np.r_[ep["mf"], np.full(nc, ep["mf"][-1])]
        ep["thr"] = np.r_[ep["thr"], np.zeros(nc)]
    ep["b"] = R.q_body_axis(ep["q"]); ep["bx"] = R.q_body_x(ep["q"])
    ep["h"] = np.linalg.norm(ep["r"], axis=1) - W.R_P
    ep["n_win"] = nw; ep["crash"] = crashed; ep["vt"] = float(st.vt[k])
    vi = W.v_inf_vector(ep["r"], ep["v"])
    ep["err_v"] = np.linalg.norm(vi - np.array([ep["vt"], 0, 0]), axis=1)
    ep["vinf"] = np.linalg.norm(vi, axis=1)
    return ep


def departure_frames(ep):
    t, nw = ep["t"], ep["n_win"]
    frames, last = [0], t[0]
    for i in range(1, len(t)):
        gap = (0.5 if ep["thr"][i] > 0.02 else 2.0) if i < nw else 8.0
        if t[i] - last >= gap - 1e-9:
            frames.append(i); last = t[i]
    return frames


def departure_hud(ep, j):
    phase = "WINDOW OPEN (network flying)" if j < ep["n_win"] else "WINDOW CLOSED, ENGINE OFF"
    vinf = ep["vinf"][j]
    vs = f"{vinf:6.1f} m/s" if vinf > 0 else " bound  "
    return (f"{phase:30s} t={ep['t'][j]:6.1f} s   alt={ep['h'][j]/1000:7.2f} km   "
            f"speed={np.linalg.norm(ep['v'][j]):6.1f} m/s   throttle={100*ep['thr'][j]:3.0f}%\n"
            f"escape velocity v_inf={vs}  target {ep['vt']:5.1f} m/s along the arrow   "
            f"|v_inf - target|={ep['err_v'][j]:6.1f} m/s")


def departure_verdict(ep, out, k):
    if ep["crash"]:
        return "CRASHED INTO PLANET A", False
    e = float(out["err_v"][k]); w = float(out["spin"][k])
    vinf = ep["vinf"][ep["n_win"] - 1]
    if vinf <= 0:
        return "STILL IN ORBIT (never escaped)", False
    if e < D.P.vinf_tol and w < D.P.w_tol:
        return f"ON COURSE FOR B   v_inf error {e:.2f} m/s", True
    if e < D.P.vinf_tol:
        return f"ON COURSE BUT SPINNING ({w:.2f} rad/s)", False
    return f"WRONG HYPERBOLA   v_inf error {e:.1f} m/s", False


def departure_extras(vt):
    def f(ax):
        ax.add_patch(Circle((0, 0), W.R_PARK, fill=False, color="#7dff8a", lw=0.8, ls="--", alpha=0.5, zorder=2))
        th = D.theta_p(vt)
        p = (W.R_PARK * np.sin(th), W.R_PARK * np.cos(th))
        ax.plot([p[0]], [p[1]], "o", color="#ffd75e", ms=4, zorder=6)
        ax.annotate("ideal burn point", p, (-70, 18), textcoords="offset points", color="#ffd75e",
                    fontsize=7.5, arrowprops=dict(arrowstyle="-", color="#ffd75e", lw=0.6), zorder=6)
        ax.annotate("", (0.97, 0.06), (0.72, 0.06), xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="-|>", color="#ffd75e", lw=1.6), zorder=6)
        ax.text(0.845, 0.085, "escape direction wanted", color="#ffd75e", fontsize=7.5, ha="center",
                transform=ax.transAxes, zorder=6)
    return f


# ----------------------------------------------------------------------
# Arrival and landing
# ----------------------------------------------------------------------

def arrival_episode(traj, out, k):
    t = traj["t"]
    r = traj["r"][:, k]
    h = np.linalg.norm(r, axis=1) - W.R_P
    end = int(np.argmax(h <= 0)) if (h <= 0).any() else len(r) - 1
    q = traj["q"][: end + 1, k]
    ep = dict(t=t[: end + 1], r=r[: end + 1], v=traj["v"][: end + 1, k], q=q, thr=traj["thr"][: end + 1, k],
              h=h[: end + 1], mf=traj["mf"][: end + 1, k], b=R.q_body_axis(q), bx=R.q_body_x(q), end=end)
    ep["n_win"] = 1 << 30
    ep["crash"] = (out["outcome"][k] == 1) and (out["speed"][k] > 2 * R.P.v_safe)
    return ep


def arrival_frames(ep):
    t, h = ep["t"], ep["h"]
    frames, last = [0], t[0]
    for i in range(1, len(t)):
        gap = 3.0 if h[i] > 8000 else (1.0 if h[i] > 2000 else (0.5 if h[i] > 300 else 0.2))
        if t[i] - last >= gap - 1e-9:
            frames.append(i); last = t[i]
    if frames[-1] != len(t) - 1:
        frames.append(len(t) - 1)
    return frames


def arrival_hud(ep, j):
    u = ep["r"][j] / np.linalg.norm(ep["r"][j])
    tilt = np.degrees(np.arccos(np.clip(ep["b"][j] @ u, -1, 1)))
    dist = W.R_P * np.arccos(np.clip(u[2], -1, 1))
    vdown = -ep["v"][j] @ u
    return (f"t={ep['t'][j]:6.1f} s   alt={max(ep['h'][j], 0)/1000:7.2f} km   falling at {vdown:6.1f} m/s   "
            f"speed={np.linalg.norm(ep['v'][j]):6.1f} m/s\n"
            f"nose from vertical={tilt:5.1f} deg   throttle={100*ep['thr'][j]:3.0f}%   to pad={dist:8.1f} m")


def arrival_verdict(out, k):
    if out["landed"][k]:
        return f"LANDED  {out['dist'][k]:.1f} m from the pad at {out['speed'][k]:.2f} m/s", True
    if out["outcome"][k] == 0:
        return "STILL FLYING WHEN TIME RAN OUT", False
    if out["outcome"][k] == 2:
        return "FLEW AWAY", False
    bits = []
    if out["speed"][k] >= R.P.v_safe:
        bits.append(f"{out['speed'][k]:.1f} m/s")
    if out["dist"][k] >= R.P.pad_radius:
        bits.append(f"{out['dist'][k]:.0f} m off the pad")
    if out["tilt"][k] >= R.P.tilt_safe:
        bits.append(f"tilted {np.degrees(out['tilt'][k]):.0f} deg")
    if out["wmag"][k] >= R.P.w_safe:
        bits.append("spinning")
    return ("CRASHED: " if out["speed"][k] > 2 * R.P.v_safe else "BAD TOUCHDOWN: ") + ", ".join(bits), False
