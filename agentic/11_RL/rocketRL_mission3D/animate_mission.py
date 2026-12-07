"""The mission movie: launch from A, departure, cruise, arrival and landing on B.

Same four cameras as the landing and orbit films:

  map       a 2D view in the orbit plane with the rocket drawn enlarged so its
            orientation shows. It follows the action: planet A's frame for the
            launch and departure, the whole star system for the cruise, and
            planet B's frame (pad at the top) for the arrival.
  chase     zooming chase camera, in the frame of the nearest planet
  close-up  true-scale 3D camera circling the rocket
  onboard   the camera on the side of the rocket, looking down

The clock runs at different speeds (shown in the HUD): close to real time for
the burns, hundreds of times faster for the coasts.
"""

import sys
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle

import os as _os
_here = _os.path.dirname(_os.path.abspath(__file__))
for _p in (_here, _os.path.dirname(_here)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import rocket3d as R                      # noqa: E402
import world as W                         # noqa: E402
import sim as S                           # noqa: E402
from animate3d import (BG, GROUND, TRAIL, Rocket2D, Burst, _style2d, panel_onboard,   # noqa: E402
                       add_fuel_bar)
import animate_orbit as AO                # noqa: E402

import animate3d as A3                   # noqa: E402

ORBIT_COL = "#7dff8a"
FPS = 15            # playback rate the time-lapse factor in the HUD refers to
A_COL = A3.PLANETS["A"][0]   # planet A: blue
B_COL = A3.PLANETS["B"][0]   # planet B: grey
PLAN_COL = "#3a4a6b"

PHASE_LABEL = {
    "launch": "LAUNCH  (launch network)",
    "parking": "PARKING ORBIT  (coasting to the departure window)",
    "departure": "DEPARTURE  (departure network)",
    "cruise": "CRUISE  (engine off)",
    "tcm1": "COURSE CORRECTION 1  (planner, reaction wheels + engine)",
    "tcm2": "COURSE CORRECTION 2  (planner, reaction wheels + engine)",
    "approach": "APPROACH  (engine off, turning nose-first)",
    "landing": "ARRIVAL AND LANDING  (landing network)",
}


def localise(rec, eph, pad_dir):
    """Per-row positions in A's frame, B's pad frame and the star frame, and
    the local frame each camera uses (the nearest planet's)."""
    t, r, v, q = rec["t"], rec["r"], rec["v"], rec["q"]
    pa = np.stack([eph.A(tt)[0] for tt in t]); va = np.stack([eph.A(tt)[1] for tt in t])
    pb = np.stack([eph.B(tt)[0] for tt in t]); vb = np.stack([eph.B(tt)[1] for tt in t])
    beta = W.angle_of(pad_dir)
    rA, vA = r - pa, v - va
    rB = S.rot_vec_y(r - pb, -beta); vB = S.rot_vec_y(v - vb, -beta)
    qB = S.q_mul(np.repeat(S.q_about_y(-beta), len(t), 0), q)
    dA, dB = np.linalg.norm(rA, axis=1), np.linalg.norm(rB, axis=1)
    early = np.isin(rec["phase"], ["launch", "parking", "departure"])
    late = np.isin(rec["phase"], ["approach", "landing"])
    useB = late | (~early & (dB < dA))
    rl = np.where(useB[:, None], rB, rA); vl = np.where(useB[:, None], vB, vA)
    ql = np.where(useB[:, None], qB, q)
    return dict(t=t, phase=rec["phase"], rA=rA, vA=vA, rB=rB, vB=vB, qB=qB, rS=r, vS=v, qS=q,
                pa=pa, pb=pb, useB=useB, r=rl, v=vl, q=ql, mf=rec["mf"], thr=rec["thr"],
                h=np.linalg.norm(rl, axis=1) - W.R_P, b=R.q_body_axis(ql), bx=R.q_body_x(ql),
                dA=dA, dB=dB, beta=beta)


def frame_schedule(ep, hold=24, keep=None):
    """Indices of the recorded rows to draw, and the time-lapse factor of each.
    keep(i) -> bool restricts the film to some rows (a single phase, say)."""
    t, ph, thr, h = ep["t"], ep["phase"], ep["thr"], ep["h"]
    idx = [i for i in range(len(t)) if keep is None or keep(i)]
    frames, speed = [idx[0]], [1]
    last = t[idx[0]]
    for i in idx[1:]:
        p = ph[i]
        if p == "launch":
            gap = 0.25 if t[i] < 12 else 1.0
        elif p == "parking":
            gap = 10.0
        elif p == "departure":
            gap = 0.5 if thr[i] > 0.02 else 2.0
        elif p in ("tcm1", "tcm2"):
            gap = 1.0
        elif p == "cruise":
            gap = 150.0 if min(ep["dA"][i], ep["dB"][i]) > 300e3 else 30.0
        elif p == "approach":
            gap = 20.0
        else:  # landing
            gap = 3.0 if h[i] > 8000 else (1.0 if h[i] > 2000 else (0.5 if h[i] > 300 else 0.2))
        if t[i] - last >= gap - 1e-9:
            frames.append(i); speed.append(gap * FPS); last = t[i]
    if frames[-1] != idx[-1]:
        frames.append(idx[-1]); speed.append(1)
    return frames + [idx[-1]] * hold, speed + [0] * hold


def _clock(t):
    h = int(t // 3600); m = int((t % 3600) // 60); s = t % 60
    return f"{h:d}:{m:02d}:{s:04.1f}"


def panel_map(ax, ep, eph, rng):
    """Scene-switching 2D map: A frame, star frame, B pad frame."""
    _style2d(ax)
    ax.set_xticks([]); ax.set_yticks([])
    Rp = W.R_P
    # ---- star field (axes coordinates, fixed) ----
    sx, sy = rng.uniform(0, 1, 260), rng.uniform(0, 1, 260)
    ax.scatter(sx, sy, s=rng.uniform(0.3, 2.5, 260), color="white", alpha=0.5, lw=0, transform=ax.transAxes, zorder=0)
    # ---- A scene ----
    A_art = []
    A_art.append(ax.add_patch(Circle((0, 0), Rp, color=A_COL, zorder=1)))
    A_art.append(ax.add_patch(Circle((0, 0), W.R_PARK, fill=False, color=ORBIT_COL, lw=0.8, ls="--", alpha=0.5, zorder=2)))
    A_art.append(ax.plot([0], [Rp], marker="v", color="white", ms=6, zorder=5)[0])
    A_art.append(ax.add_patch(Circle((0, 0), W.SOI_A, fill=False, color="#556080", lw=0.8, ls=":", zorder=2)))
    A_art.append(ax.text(0, -W.SOI_A * 0.93, "edge of A's sphere of influence", color="#7080a0", fontsize=7,
                         ha="center", zorder=2))
    trA, = ax.plot([], [], color=TRAIL, lw=1.4, zorder=4); A_art.append(trA)
    # ---- star scene ----
    S_art = []
    a = np.linspace(0, 2 * np.pi, 400)
    S_art.append(ax.plot(W.R_A * np.sin(a), W.R_A * np.cos(a), color=A_COL, lw=0.7, ls="--", alpha=0.6, zorder=1)[0])
    S_art.append(ax.plot(W.R_B * np.sin(a), W.R_B * np.cos(a), color=B_COL, lw=0.7, ls="--", alpha=0.6, zorder=1)[0])
    S_art.append(ax.add_patch(Circle((0, 0), 0.06 * W.R_A, color="#ffd75e", zorder=3)))
    S_art.append(ax.add_patch(Circle((0, 0), 0.10 * W.R_A, color="#ffd75e", alpha=0.18, zorder=2)))
    pA = ax.add_patch(Circle((0, 0), 0.035 * W.R_B, color=A_COL, zorder=4)); S_art.append(pA)
    pB = ax.add_patch(Circle((0, 0), 0.035 * W.R_B, color=B_COL, zorder=4)); S_art.append(pB)
    lA = ax.text(0, 0, "A (home)", color=A3.PLANETS["A"][1], fontsize=9, weight="bold", zorder=6); S_art.append(lA)
    lB = ax.text(0, 0, "B (target)", color=A3.PLANETS["B"][1], fontsize=9, weight="bold", zorder=6); S_art.append(lB)
    trS, = ax.plot([], [], color=TRAIL, lw=1.4, zorder=5); S_art.append(trS)
    # ---- B scene (pad frame, pad on top) ----
    B_art = []
    B_art.append(ax.add_patch(Circle((0, 0), Rp, color=B_COL, zorder=1)))
    B_art.append(ax.plot([0], [Rp], marker="v", color="white", ms=6, zorder=5)[0])
    B_art.append(ax.add_patch(Circle((0, 0), W.SOI_B, fill=False, color="#556080", lw=0.8, ls=":", zorder=2)))
    trB, = ax.plot([], [], color=TRAIL, lw=1.4, zorder=4); B_art.append(trB)
    rk = Rocket2D(ax, z=7)
    title = ax.set_title("", color="#dddddd", fontsize=10)
    scale_txt = ax.text(0.02, 0.02, "", transform=ax.transAxes, color="#9aa4ae", fontsize=7.5, zorder=9)

    def in_plane(r, b):
        """x-z coordinates (cross-track folded into the radius) and the body axis in the plane."""
        rad = np.linalg.norm(r)
        X = r[0]; Z = np.sign(r[2] + 1e-9) * np.sqrt(max(rad**2 - X**2, 0.0))
        bb = np.array([b[0], b[2]]); n = np.linalg.norm(bb)
        return X, Z, (bb / n if n > 1e-9 else np.array([0.0, 1.0]))

    def update(j, i):
        ph = ep["phase"][j]
        sceneA = (ph in ("launch", "parking", "departure")) or (ph in ("cruise", "tcm1") and ep["dA"][j] < 160e3)
        sceneB = (ph in ("approach", "landing")) or (ep["dB"][j] < 260e3 and not sceneA)
        sceneS = not (sceneA or sceneB)
        for art, on in ((A_art, sceneA), (S_art, sceneS), (B_art, sceneB)):
            for a_ in art:
                a_.set_visible(on)
        if sceneA:
            r = ep["rA"][j]; b = R.q_body_axis(ep["qS"][j][None])[0]
            ext = max(1.55 * Rp, 1.25 * np.linalg.norm(r))
            X, Z, bb = in_plane(r, b)
            k0 = 0
            mask = ep["dA"][: j + 1] < 400e3
            trA.set_data(ep["rA"][: j + 1][mask, 0], np.sign(ep["rA"][: j + 1][mask, 2]) *
                         np.sqrt(np.maximum(np.sum(ep["rA"][: j + 1][mask] ** 2, 1) - ep["rA"][: j + 1][mask, 0] ** 2, 0)))
            ax.set_xlim(-ext, ext); ax.set_ylim(-ext, ext)
            title.set_text("map: planet A's frame")
        elif sceneB:
            r = ep["rB"][j]; b = R.q_body_axis(ep["qB"][j][None])[0]
            ext = max(1.75 * Rp, 1.25 * np.linalg.norm(r))
            X, Z, bb = in_plane(r, b)
            m = ep["dB"][: j + 1] < 400e3
            rr = ep["rB"][: j + 1][m]
            trB.set_data(rr[:, 0], np.sign(rr[:, 2]) * np.sqrt(np.maximum(np.sum(rr**2, 1) - rr[:, 0] ** 2, 0)))
            cy = 0.0 if ext > 3 * Rp else 0.25 * Rp
            ax.set_xlim(-ext, ext); ax.set_ylim(cy - ext, cy + ext)
            title.set_text("map: planet B's frame (pad on top)")
        else:
            r = ep["rS"][j]; b = R.q_body_axis(ep["qS"][j][None])[0]
            ext = 1.12 * W.R_B
            X, Z, bb = r[0], r[2], np.array([b[0], b[2]]) / max(np.hypot(b[0], b[2]), 1e-9)
            trS.set_data(ep["rS"][: j + 1, 0], ep["rS"][: j + 1, 2])
            pa, pb = ep["pa"][j], ep["pb"][j]
            pA.center = (pa[0], pa[2]); pB.center = (pb[0], pb[2])
            lA.set_position((pa[0] + 0.05 * W.R_B, pa[2])); lB.set_position((pb[0] + 0.05 * W.R_B, pb[2]))
            ax.set_xlim(-ext, ext); ax.set_ylim(-ext, ext)
            title.set_text("map: the star system")
        scale = 160.0 * ext / (1.55 * Rp)
        rk.update(X, Z, bb[0], bb[1], scale, ep["thr"][j], ep["t"][j])
        if sceneS:
            scale_txt.set_text(f"width {2*ext/1e3:,.0f} km   rocket drawn {scale:,.0f}x, planets ~{0.035*W.R_B/Rp:.0f}x")
        else:
            scale_txt.set_text(f"width {2*ext/1e3:,.0f} km   rocket drawn {scale:,.0f}x size")
    return update


def _hud(ep, j, speed):
    ph = ep["phase"][j]
    which = "B" if ep["useB"][j] else "A"
    alt = ep["h"][j]
    sp = np.linalg.norm(ep["v"][j])
    u = ep["r"][j] / np.linalg.norm(ep["r"][j])
    tilt = np.degrees(np.arccos(np.clip(ep["b"][j] @ u, -1, 1)))
    lapse = "real time" if speed <= 1.5 else f"x{speed:,.0f}"
    line1 = f"{PHASE_LABEL.get(ph, ph):58s} mission clock {_clock(ep['t'][j])}   ({lapse})"
    if alt < 200e3:
        dist = f"alt above {which}={alt/1000:8.2f} km"
    else:
        dist = f"to A {ep['dA'][j]/1e3:8.0f} km  to B {ep['dB'][j]/1e3:8.0f} km"
    line2 = (f"{dist}   speed rel. {which}={sp:6.1f} m/s   nose from {which}'s vertical={tilt:5.1f} deg   "
             f"throttle={100*ep['thr'][j]:3.0f}%")
    return line1 + "\n" + line2


def animate_mission(out, interval=67, stride=1, header=None, hold=24, keep=None, verdict=None):
    rec, eph, pad_dir = out["rec"], out["eph"], out["pad_dir"]
    ep = localise(rec, eph, pad_dir)
    ep["thr"] = ep["thr"].copy(); ep["thr"][-1] = 0.0          # engine off at touchdown
    # the chase camera draws its whole trail until n_win, then the last 400 rows:
    # start that at the switch to B's frame so A's trail is not drawn near B's pad
    ep["n_win"] = int(np.argmax(ep["useB"])) if ep["useB"].any() else 1 << 30
    ep["crash"] = not out.get("landed", False) and out.get("result", "") != "launch failed"
    frames, speeds = frame_schedule(ep, hold=hold, keep=keep)
    if stride > 1:
        body = frames[:-hold][::stride]; sb = speeds[:-hold][::stride]
        frames = body + frames[-hold:][: max(1, hold // stride)]
        speeds = [s * stride for s in sb] + [0] * max(1, hold // stride)
    ep["n_flight"] = len(frames) - hold if stride == 1 else len(frames) - max(1, hold // stride)
    fig = plt.figure(figsize=(12, 10.8), facecolor=BG)
    rng = np.random.default_rng(3)
    cur = ["B" if ep["useB"][frames[0]] else "A"]
    A3.set_planet(cur[0])
    ax1 = fig.add_subplot(2, 2, 1); ax2 = fig.add_subplot(2, 2, 2)
    ax3 = fig.add_subplot(2, 2, 3, projection="3d"); ax4 = fig.add_subplot(2, 2, 4)
    ups = [panel_map(ax1, ep, eph, rng), AO.panel_chase_2d(ax2, ep, rng), AO.panel_closeup_3d(ax3, ep),
           panel_onboard(ax4, ep)]
    fuel_h = 0.2 / 10.8
    hud = fig.text(0.5, 0.012 + fuel_h + 0.012, "", color="#e0e0e0", ha="center", va="bottom",
                   family="monospace", fontsize=8.5, linespacing=1.5)
    fuel = add_fuel_bar(fig, [0.34, 0.012, 0.32, fuel_h], W.TANK)
    if header:
        fig.text(0.5, 0.985, header, color="white", ha="center", va="top", fontsize=12.5, weight="bold",
                 linespacing=1.5)
    good = bool(out.get("landed", False))
    msg = ("LANDED ON PLANET B" + f"   {out['land_dist']:.1f} m from the pad at {out['land_speed']:.2f} m/s"
           if good else f"MISSION FAILED: {out.get('result', '')}")
    if verdict is not None:
        msg, good = verdict
    vtxt = fig.text(0.5, 0.5, msg, color="#7dff8a" if good else "#ff5a5a", ha="center", va="center",
                    fontsize=19, weight="bold", visible=False,
                    bbox=dict(boxstyle="round,pad=0.5", fc="#0b0d17dd", ec="#7dff8a" if good else "#ff5a5a", lw=2))

    def update(i):
        j = frames[i]
        want = "B" if ep["useB"][j] else "A"
        if want != cur[0]:                      # switching planets: recolour the cameras
            cur[0] = want
            A3.set_planet(want)
            ax2.patches[0].set_color(A3.GROUND)
            ax3.cla()
            ups[2] = AO.panel_closeup_3d(ax3, ep)
        for u in ups:
            u(j, i)
        hud.set_text(_hud(ep, j, speeds[i] if i < len(speeds) else 0))
        fuel(ep["mf"][j], ep["thr"][j] if i < ep["n_flight"] else 0.0)
        vtxt.set_visible(i >= ep["n_flight"] + 2)
        return ()

    fig.subplots_adjust(left=0.04, right=0.98, bottom=0.1, top=0.95 if header is None else 0.895,
                        wspace=0.12, hspace=0.26)
    return fig, FuncAnimation(fig, update, frames=len(frames), interval=interval, blit=False), ep, frames
