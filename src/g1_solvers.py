"""The solvers of src/solvers on the G1. CMA-ES, pattern search + annealing and FD-iLQR are the very same functions; only the linearisation, the closed-loop roll-out and the desaturation
underneath are replaced by plain-MuJoCo versions for 29 actuators. The multiple-shooting event SQP keeps its Riccati active-set subproblem and its grid; its event rows are the 28 end-point
clearances of the foot capsules, the joint stops and the torque limits (capsule on plane: one contact per end point, so no mesh rule is needed). The torque limits are events here because MuJoCo's implicit
integrators drop the damping derivative of a clamped actuator: the velocity after the step jumps when the limit is crossed (scripts/run_g1_cross_morphology.py, data/g1_torque_limit_jump.csv).
fd_ilqr_speed is the control for the joint-speed rule: the same loop, subproblem, grid and line search as ms_sqp and the same 29 joint-speed rows, but plain central differences on the raw tape and no other rows."""
import types
import numpy as np, mujoco
import g1_env as G
from solvers import raw_search, desat_search, fd_ilqr, ms_sqp as MS, spline_ps, tv_lqr
from solvers.common import Job, DEFT, FDMS
NU, DEC = G.NU, G.DEC; NM = 28 + 4 * NU   # rows: capsule end points, lower and upper joint stops, torque limits (in rad of target), rated joint speed (rad/s)

class OneStep:
    """one control step from snapshot t. Columns: state (2 nv), u[t-1], u[t-2] (always zero here), u[t]"""
    def __init__(s, P): s.P, s.nv = P, P.m.nv; s.ns = 2 * s.nv; s.nz = s.ns + 3 * NU; s.scale = np.concatenate([np.full(s.nv, 1.), np.full(s.nv, 20.), np.full(3 * NU, 1.)]); s.cols = [i for i in range(s.nz) if not s.ns + NU <= i < s.ns + 2 * NU]; j = P.m.jnt_range[1:]; s.jl, s.jh = j[:, 0], j[:, 1]
    def call(s, t, z, a, ref=None, ev=None, sp=None):
        """end state minus ref in tangent coordinates (ref None: returns the raw end state). ev: dict that receives margins, progress and the contact list of the 4 substeps. sp: [4, 30], receives only joint-speed margins and progress"""
        P = s.P; m, d = P.m, P.d; mujoco.mj_setState(m, d, P.snaps[t], G.STATE); P.nroll += 1 / 16
        if z is not None: mujoco.mj_integratePos(m, d.qpos, z[:s.nv], 1.); d.qvel += z[s.nv:s.ns]; p = P.target(a[t - 1] if t else 0) + z[s.ns:s.ns + NU]; q = P.target(a[t]) + z[-NU:]
        else: p, q = P.target(a[t - 1] if t else 0), P.target(a[t])
        for k in range(DEC):
            d.ctrl[:] = p if k < P.lag[t] else q; j, w = (d.qpos[7:].copy(), d.qvel[6:].copy()) if ev is not None else (None, None); mujoco.mj_step(m, d)
            if ev is not None: ev["marg"][k] = np.concatenate([P.clear(d), j - s.jl, s.jh - j, P.lim / P.kp - np.abs(d.ctrl - j - P.kv / P.kp * w), P.vlim - np.abs(d.qvel[6:])]); ev["prog"][k] = d.qpos[0]; ev["sig"][k] = d.contact.geom[:d.ncon].tobytes()
            if sp is not None: sp[k, :NU] = P.vlim - np.abs(d.qvel[6:]); sp[k, NU] = d.qpos[0]
        if ref is None: return d.qpos.copy(), d.qvel.copy()
        y = np.empty(s.ns); mujoco.mj_differentiatePos(m, y[:s.nv], 1., ref[0], d.qpos); y[s.nv:] = d.qvel - ref[1]; return y
    def central(s, a, t, eps=1e-6, cols=None):
        ref = s.call(t, None, a); J = np.zeros((s.ns, s.nz))
        for i in s.cols if cols is None else cols: z = np.zeros(s.nz); h = z[i] = eps * s.scale[i]; p = s.call(t, z, a, ref); z[i] = -h; J[:, i] = (p - s.call(t, z, a, ref)) / (2 * h)
        return J
    def central_speed(s, a, t, eps=1e-6):
        """central() with the joint-speed margins and the progress read off the same roll-outs. -> J (bit for bit the one of central), margins and derivatives in the layout of event(); all other rows stay at +inf / 0"""
        m = np.full((DEC, NM), np.inf); q, u, v = np.zeros((3, DEC, NU + 1)); ref = s.call(t, None, a, sp=q); m[:, -NU:] = q[:, :NU]; J, dM, dp = np.zeros((s.ns, s.nz)), np.zeros((DEC, NM, s.nz)), np.zeros((DEC, s.nz)); ok = np.zeros(s.nz, bool)
        for i in s.cols: z = np.zeros(s.nz); h = z[i] = eps * s.scale[i]; p = s.call(t, z, a, ref, sp=u); z[i] = -h; J[:, i] = (p - s.call(t, z, a, ref, sp=v)) / (2 * h); g = (u - v) / (2 * h); dM[:, -NU:, i], dp[:, i], ok[i] = g[:, :NU], g[:, NU], True
        return J, m, dM, dp, ok
    def event(s, a, t, side):
        """differences that keep the contact list and the joint-stop pattern of the step; one-sided where a desaturated value only acts in one direction"""
        new = lambda: dict(marg=np.zeros((DEC, NM)), prog=np.zeros(DEC), sig=[b""] * DEC); e0 = new(); ref = s.call(t, None, a, None, e0); n0 = e0["marg"] < 0; J, dM, dp = np.zeros((s.ns, s.nz)), np.zeros((DEC, NM, s.nz)), np.zeros((DEC, s.nz)); ok = np.zeros(s.nz, bool)
        for i in s.cols:
            sd = side.ravel()[i - s.ns] if i >= s.ns else 0
            for eps in (1e-5, 1e-6, 1e-7, 1e-8):
                g = []
                for sg in (1, -1) if sd == 0 else (sd,):
                    z = np.zeros(s.nz); h = z[i] = sg * eps * s.scale[i]; e = new(); y = s.call(t, z, a, ref, e)
                    if e["sig"] == e0["sig"] and ((e["marg"] < 0) == n0).all(): g.append((y / h, (e["marg"] - e0["marg"]) / h, (e["prog"] - e0["prog"]) / h))
                if g: J[:, i], dM[:, :, i], dp[:, i] = [sum(x[q] for x in g) / len(g) for q in range(3)]; ok[i] = True; break
        return J, e0["marg"], dM, dp, ok

def weights(P):
    """as for the duck: base position 30, base attitude 16, joints 1, velocities scaled down; input weight .05"""
    nv = P.m.nv; q = np.zeros(2 * nv + 2 * NU); q[:3] = 30; q[3:6] = 16; q[6:nv] = 1; q[nv:nv + 3] = .25; q[nv + 3:nv + 6] = .02; q[nv + 6:2 * nv] = 6e-4; return q, .05

def rollout(P, a, ff, K, lo, xoff=None, gain=1., clip=.5):
    """closed loop around the stored run P.snaps; returns the float32 tape that was applied"""
    m, d = P.m, P.d; n = lo + len(K); b = np.array(a[:n], np.float32); c = b.copy(); c[lo:n] += np.asarray(ff, np.float32); mujoco.mj_setState(m, d, P.snaps[lo], G.STATE); P.nroll += 1; nv = m.nv; z = np.zeros(K.shape[2]); prev = P.target(a[lo - 1]) if lo else P.pose; oq = 1                    # state vector: time, qpos, qvel, ...
    for t in range(lo, n):
        r = P.snaps[t]; mujoco.mj_differentiatePos(m, z[:nv], 1., r[oq:oq + m.nq], d.qpos); z[nv:2 * nv] = d.qvel - r[oq + m.nq:oq + m.nq + nv]; z[2 * nv:2 * nv + NU] = b[t - 1] - c[t - 1] if t > lo else 0; u = -gain * (K[t - lo] @ (z - xoff[t - lo] if xoff is not None else z))
        if not np.isfinite(u).all(): return None
        b[t] = c[t] + np.clip(u, -clip, clip).astype(np.float32); tg = P.target(b[t]); L = P.lag[t]
        for k in range(DEC): d.ctrl[:] = prev if k < L else tg; mujoco.mj_step(m, d)
        prev = tg
    return b if np.isfinite(b).all() else None

def sides(P, a, tol=2e-6): l, h, use, act, _ = G.desat_bounds(P, a); l, h = np.where(use, l, -9.), np.where(use, h, 9.); s = np.where(a <= l + tol, 1, 0) + np.where(a >= h - tol, -1, 0); s[use == 0] = 0; return s, l - a, h - a

L_ = types.SimpleNamespace(OneStep=OneStep, weights=weights, augment=tv_lqr.augment, rollout=rollout)
def adapt():
    """points the shared solver modules to the G1 (one process works on one robot only)"""
    for m in (raw_search, fd_ilqr, MS, tv_lqr): m.NJ = NU
    raw_search.desat = G; fd_ilqr.L = MS.L = L_
def prepare(P): P.freeq = P.freev = 0; P.dir = np.array([1., 0, 0]); return P

def ms_sqp(P, a0, budget, seed=0, events=True, **k):
    """events=False (fd_ilqr_speed): no desaturation, central differences, joint-speed rows only, action change bounded by +-`box` rad instead of the torque range; everything else is shared"""
    windows, mu0, R, box, clip = [{**(DEFT if events else FDMS), **k}[c] for c in ("windows", "mu0", "R", "box", "clip")]; s = Job(P, a0, budget); Mu = {M: mu0 for M in windows}; stuck = 0; s.info.update(fallbacks=0, rho=[], state_cols=[]); O = OneStep(P); ns = O.ns; nx = ns + 2 * NU
    def clean():
        if not events: return s.refresh()
        b, i = G.desat_g1(P, s.a); s.info["fallbacks"] += int(i["fallback"]); s.a = np.array(b); s.refresh()
    clean()
    while s.left() > 0 and stuck < 12 * len(windows):
        M = windows[s.iters % len(windows)]; s.iters += 1; lo = s.window(M); s.refresh(); side, l, h = sides(P, s.a) if events else (None, np.full(s.a.shape, -box), np.full(s.a.shape, box)); St = []; kT = int(np.floor(s.v - 1e-12)); N = s.n - lo
        for t in range(lo, s.n):
            if s.left() <= 0: break
            St.append(O.event(s.a, t, np.stack([side[t - 1], side[t - 1] * 0, side[t]])) if events else O.central_speed(s.a, t))
        if len(St) < N: break
        l, h = l[lo:lo + N].clip(-box, 0), h[lo:lo + N].clip(0, box); C, ms, ws = [], [], []; e = np.array([[np.abs(St[t][0][:, -NU:]).max(0), np.abs(St[t + 1][0][:, ns:ns + NU]).max(0) if t + 1 < N else np.zeros(NU)] for t in range(N)]); s.act.append(float((e.max(1) > 1e-7).mean())); s.info["state_cols"].append(float(np.mean([x[4][:ns].mean() for x in St])))
        for t, (J, m0, dM, dp, ok) in enumerate(St):
            sg = np.where(m0 < 0, -1., 1.); near = np.abs(m0) < np.r_[np.full(28, .02), np.full(2 * NU, .25), np.full(NU, .1), np.full(NU, 6.)]
            if t == N - 1: near[kT % DEC + 1:] = False
            i, j = np.nonzero(near); mm = m0[i, j] * sg[i, j]; C.append(sg[i, j][:, None] * dM[i, j]); ms.append(mm); ws.append(np.minimum(1e-5, .5 * mm))
        g = St[-1][3][kT % DEC]; Js = [x[0] for x in St]; best = None
        for _try in range(4):
            for mu in (Mu[M], Mu[M] * 6, Mu[M] / 6) if _try == 0 else (Mu[M],):
                for rho in (0., 1e2, 1e4):
                    if s.left() <= 0: break
                    try: k, K, X = MS.riccati(P, Js, g, None, C, ms, ws, rho, mu, l, h, 4, R)
                    except np.linalg.LinAlgError: continue
                    if not np.isfinite(k).all(): continue
                    prev = -1.
                    for al in (1, .5, .25, .1, .03, .01):
                        x = np.zeros((N, nx)); x[1:, ns:ns + NU] = -al * k[:-1]; b = rollout(P, s.a, al * k, K, lo, x, clip=clip)
                        if b is None: continue
                        r = P.roll(b, lo)
                        if not r.ok: continue
                        val = s.v - r.v
                        if val > 1e-7 and (best is None or val > best[0]): best = (val, b, rho, mu)
                        if 1e-7 < val < prev: break
                        prev = val
            if best is not None: Mu[M] = float(np.clip(best[3], 1e-6, 1e4)); break
            Mu[M] = min(Mu[M] * 36, 1e4)
        stuck = 0 if best else stuck + 1
        if best is not None: s.take(best[1]); s.info["rho"].append(best[2] > 0); clean()
    for k in ("rho", "state_cols"): s.info[k] = float(np.mean(s.info[k])) if s.info[k] else float("nan")
    return s.out()
def fd_ilqr_speed(P, a0, budget, seed=0, **k): return ms_sqp(P, a0, budget, seed, events=False, **k)
SOLVERS = dict(raw_cma=raw_search.cma, raw_sa=raw_search.sa, fd_ilqr=fd_ilqr.solve, fd_ilqr_speed=fd_ilqr_speed, spline_ps=spline_ps.solve, spline_cma=spline_ps.cma, desat_sa=desat_search.sa, ms_sqp=ms_sqp)
