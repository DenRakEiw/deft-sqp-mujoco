"""The solvers of src/solvers on the two hands (Shadow Hand E3M5, Faive Hand P0). CMA-ES, pattern search + annealing and FD-iLQR are the very same functions; the linearisation, closed-loop roll-out and desaturation underneath are
plain-MuJoCo versions for commands that act without delay. The multiple-shooting event SQP keeps the Riccati active-set subproblem and its grid; its event rows are the distances between the object
and every hand geom (measured up to 4 mm before touch in a second copy of the model) and the joint and tendon stops. Contacts between fingers belong to the event pattern that the differences keep, but have no rows of their own.
The scored angle is a sum over the steps, so it is carried along as one more state (it takes a slot of the delay ring, which the hand does not have).
fd_ms is the control for the solver structure: the same loop, subproblem, mu grid and line search as ms_sqp, but plain central differences on the raw tape and no event rows (rho = 0 only)."""
import types
import numpy as np, mujoco
import shadow_env as H
from solvers import raw_search, desat_search, fd_ilqr, ms_sqp as MS, spline_ps, tv_lqr
from solvers.common import Job, DEFT, FDMS
NU, NJ, DEC, DEAD = H.NU, 24, H.DEC, 3e-7                                  # NU, NJ are set by adapt(); DEAD: how far a desaturated value lies outside its window

class OneStep:
    """one control step from snapshot t. Columns: state (2 nv), u[t-1], u[t-2] (both always zero here), u[t]"""
    def __init__(s, P): s.P, s.nv = P, P.m.nv; s.ns = 2 * s.nv; s.nz = s.ns + 3 * NU; s.scale = np.concatenate([np.full(s.nv, 1.), np.full(s.nv, 20.), np.full(3 * NU, 1.)]); s.scale[NJ:NJ + 3] = .05; s.cols = [*range(s.ns), *range(s.nz - NU, s.nz)]; j = P.m.jnt_range[:NJ]; g = P.m.jnt_margin[:NJ]; s.jl, s.jh = j[:, 0] + g, j[:, 1] - g; s.tr = P.m.tendon_range[P.tl].T; s.nh = len(P.hand); s.nm = s.nh + 2 * NJ + 2 * len(P.tl)
    def call(s, t, z, a, ref=None, ev=None):
        """end state minus ref in tangent coordinates (ref None: raw end state with the angle). ev: receives margins and the contact list of the 10 physics steps"""
        P = s.P; m, d = P.m, P.d; mujoco.mj_setState(m, d, P.snaps[t], H.STATE); P.nroll += 1 / H.T; d.ctrl[:] = a[t]
        if z is not None: mujoco.mj_integratePos(m, d.qpos, z[:s.nv], 1.); d.qvel += z[s.nv:s.ns]; d.ctrl[:] += z[-NU:]
        q0 = d.qpos[P.oq + 3:P.oq + 7].copy()
        if ev is None: mujoco.mj_step(m, d, nstep=DEC)
        else:
            for k in range(DEC):
                j = d.qpos[:NJ].copy(); q = d.qpos.copy(); mujoco.mj_step(m, d); M = ev["marg"][k]; M[:s.nh] = P.distances(q, d)
                tl = d.ten_length[P.tl]; M[s.nh:] = np.concatenate([j - s.jl, s.jh - j, tl - s.tr[0], s.tr[1] - tl]); ev["sig"][k] = d.contact.geom[:d.ncon].tobytes()
        an = H.turn(d.qpos[P.oq + 3:P.oq + 7], q0)
        if ref is None: return d.qpos.copy(), d.qvel.copy(), an
        y = np.empty(s.ns + 1); mujoco.mj_differentiatePos(m, y[:s.nv], 1., ref[0], d.qpos); y[s.nv:s.ns] = d.qvel - ref[1]; y[s.ns] = an - ref[2]
        return y
    def central(s, a, t, eps=1e-6, cols=None):
        ref = s.call(t, None, a); J = np.zeros((s.ns + 1, s.nz))
        for i in s.cols if cols is None else cols: z = np.zeros(s.nz); h = z[i] = eps * s.scale[i]; p = s.call(t, z, a, ref); z[i] = -h; J[:, i] = (p - s.call(t, z, a, ref)) / (2 * h)
        return J
    def event(s, a, t, side):
        """differences that keep the contact list and the joint-stop pattern of the step; one-sided where a desaturated value only acts in one direction"""
        new = lambda: dict(marg=np.zeros((DEC, s.nm)), sig=[b""] * DEC); e0 = new(); ref = s.call(t, None, a, None, e0); n0 = e0["marg"] < 0; J, dM = np.zeros((s.ns + 1, s.nz)), np.zeros((DEC, s.nm, s.nz)); ok = np.zeros(s.nz, bool)
        for i in s.cols:
            sd = side[i - s.nz + NU] if i >= s.ns else 0
            for eps in (1e-6, 1e-7, 1e-8) if sd == 0 else (1e-5, 3e-6, 1e-6):
                g = []
                for sg in (1, -1) if sd == 0 else (sd,):
                    z = np.zeros(s.nz); h = z[i] = sg * eps * s.scale[i]; e = new(); y = s.call(t, z, a, ref, e)
                    if e["sig"] == e0["sig"] and ((e["marg"] < 0) == n0).all(): h -= sd * DEAD; g.append((y / h, (e["marg"] - e0["marg"]) / h))
                if g: J[:, i], dM[:, :, i] = [sum(x[q] for x in g) / len(g) for q in range(2)]; ok[i] = True; break
        return J, e0["marg"], dM, ok

def weights(P):
    """joints 1, object position 30, object attitude 1 (it is meant to change), velocities scaled down; input weight .05"""
    nv = P.m.nv; q = np.zeros(2 * nv + 2 * NU); q[:NJ] = 1; q[NJ:NJ + 3] = 30; q[NJ + 3:NJ + 6] = 1; q[nv:nv + NJ] = 6e-4; q[nv + NJ:nv + NJ + 3] = .25; q[nv + NJ + 3:nv + NJ + 6] = 1e-3; return q, .05

def rollout(P, a, ff, K, lo, xoff=None, gain=1., clip=.5):
    """closed loop around the stored run P.snaps; returns the float32 tape that was applied"""
    m, d = P.m, P.d; n = lo + len(K); b = np.array(a[:n], np.float32); c = b.copy(); c[lo:n] += np.asarray(ff, np.float32); mujoco.mj_setState(m, d, P.snaps[lo], H.STATE); P.nroll += 1; nv = m.nv; z = np.zeros(K.shape[2])
    for t in range(lo, n):
        r = P.snaps[t]; mujoco.mj_differentiatePos(m, z[:nv], 1., r[1:1 + m.nq], d.qpos); z[nv:2 * nv] = d.qvel - r[1 + m.nq:1 + m.nq + nv]; u = -gain * (K[t - lo][:, :2 * nv] @ (z - xoff[t - lo] if xoff is not None else z)[:2 * nv])
        if not np.isfinite(u).all(): return None
        b[t] = c[t] + np.clip(u, -clip, clip).astype(np.float32); d.ctrl[:] = b[t]; mujoco.mj_step(m, d, nstep=DEC)
    return b if np.isfinite(b).all() else None

def sides(P, a, tol=2e-6): l, h, *_ = H.desat_bounds(P, a); f = np.isfinite(l) & np.isfinite(h); l, h = np.where(f, l, -9.), np.where(f, h, 9.); return np.where(f, np.where(a <= l + tol, 1, 0) + np.where(a >= h - tol, -1, 0), 0), l - a, h - a

def augment(J, ns):
    """state x, previous command (unused), angle so far -> next"""
    nx = ns + 2 * NU; g = ns + NU; A, B = np.zeros((nx, nx)), np.zeros((nx, NU)); A[:ns, :ns] = J[:ns, :ns]; B[:ns] = J[:ns, -NU:]; A[g, :ns] = J[ns, :ns]; A[g, g] = 1; B[g] = J[ns, -NU:]; return A, B

L_ = types.SimpleNamespace(OneStep=OneStep, weights=weights, augment=augment, rollout=rollout)
def adapt(P):
    """points the shared solver modules to the hand (one process works on one robot only)"""
    global NU, NJ
    NU, NJ = P.nu, P.nj
    for m in (raw_search, fd_ilqr, MS, tv_lqr): m.NJ = NU
    raw_search.desat = H; fd_ilqr.L = MS.L = L_
def prepare(P): P.freev = 2 * P.m.nv + NU; P.dir = np.array([1., 0, 0]); return P                 # index of the angle in the state

def ms_sqp(P, a0, budget, seed=0, events=True, **k):
    """events=False (fd_ms): no desaturation, central differences, no rows, command change bounded by +-`box` rad instead of the active range; everything else is shared"""
    windows, mu0, R, box, clip = [{**(DEFT if events else FDMS), **k}[c] for c in ("windows", "mu0", "R", "box", "clip")]; s = Job(P, a0, budget); windows = tuple(dict.fromkeys(min(M, H.T - 1) for M in windows)); Mu = {M: mu0 for M in windows}; stuck = 0; s.info.update(fallbacks=0, rho=[], state_cols=[]); O = OneStep(P); ns = O.ns; nx = ns + 2 * NU; G = np.zeros(nx + NU); N1 = O.nh
    def clean():
        if not events: return s.refresh()
        b, i = H.desat_shadow(P, s.a); s.info["fallbacks"] += int(i["fallback"]); s.a = np.array(b); s.refresh()
    clean()
    while s.left() > 0 and stuck < 12 * len(windows):
        M = windows[s.iters % len(windows)]; s.iters += 1; lo = s.window(M); s.refresh(); side, l, h = sides(P, s.a) if events else (None, np.full(s.a.shape, -box), np.full(s.a.shape, box)); St = []; N = s.n - lo
        for t in range(lo, s.n):
            if s.left() <= 0: break
            St.append(O.event(s.a, t, side[t]) if events else (O.central(s.a, t), np.full((1, O.nm), np.inf), np.zeros((1, O.nm, O.nz)), np.ones(O.nz, bool)))
        if len(St) < N: break
        l, h = l[lo:].clip(-box, 0), h[lo:].clip(0, box); C, ms, ws = [], [], []; s.act.append(float(np.mean([np.abs(x[0][:, -NU:]).max(0) > 1e-7 for x in St]))); s.info["state_cols"].append(float(np.mean([x[3][:ns].mean() for x in St])))
        for J, m0, dM, ok in St: sg = np.where(m0 < 0, -1., 1.); near = np.abs(m0) < np.r_[np.full(N1, .95 * H.MARGIN), np.full(2 * NJ, .25), np.full(2 * len(P.tl), .0005)]; i, j = np.nonzero(near); mm = m0[i, j] * sg[i, j]; C.append(sg[i, j][:, None] * dM[i, j]); ms.append(mm); ws.append(np.minimum(1e-5, .5 * mm))
        Js = [x[0] for x in St]; G[:ns] = Js[-1][ns, :ns]; G[P.freev] = 1; G[-NU:] = Js[-1][ns, -NU:]; best = None
        for _try in range(4):
            for mu in (Mu[M], Mu[M] * 6, Mu[M] / 6) if _try == 0 else (Mu[M],):
                for rho in (0., 1e2, 1e4) if events else (0.,):
                    if s.left() <= 0: break
                    try: k, K, X = MS.riccati(P, Js, G, None, C, ms, ws, rho, mu, l, h, 4, R)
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
def fd_ms(P, a0, budget, seed=0, **k): return ms_sqp(P, a0, budget, seed, events=False, **k)
def desat_ilqr(P, a0, budget, seed=0, **_):
    """fd_ilqr.solve with two changes: every round starts from the exactly desaturated tape, and at the edge of a window the difference is taken towards the inside. No notion of contact events."""
    info = dict(fallbacks=0); cur = {}
    class Clean(Job):
        def refresh(s): b, i = H.desat_shadow(P, s.a); info["fallbacks"] += int(i["fallback"]); s.a = np.array(b); P.keep(s.a); cur["side"] = sides(P, s.a)[0]
    class Step(OneStep):
        def central(s, a, t, eps=1e-6, cols=None):
            sd = cur["side"][t]; e = np.flatnonzero(sd); J = super().central(a, t, eps, [i for i in s.cols if i < s.nz - NU or sd[i - s.nz + NU] == 0]); ref = s.call(t, None, a)
            for j in e: z = np.zeros(s.nz); h = z[s.nz - NU + j] = sd[j] * 1e-5; J[:, s.nz - NU + j] = s.call(t, z, a, ref) / (h - sd[j] * DEAD)
            return J
    old = fd_ilqr.Job, fd_ilqr.L; fd_ilqr.Job, fd_ilqr.L = Clean, types.SimpleNamespace(**{**vars(L_), "OneStep": Step})
    try: o = fd_ilqr.solve(P, a0, budget, seed)
    finally: fd_ilqr.Job, fd_ilqr.L = old
    o.info.update(info); return o
SOLVERS = dict(raw_cma=raw_search.cma, raw_sa=raw_search.sa, fd_ilqr=fd_ilqr.solve, fd_ms=fd_ms, spline_ps=spline_ps.solve, spline_cma=spline_ps.cma, desat_ilqr=desat_ilqr, desat_sa=desat_search.sa, ms_sqp=ms_sqp)
