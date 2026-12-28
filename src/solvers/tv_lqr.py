"""One-step linearisation of the full control step (state, delay ring, servo voltage) and the time-varying LQR built on it."""
import ctypes as C
import numpy as np
from env_wrap import NJ, ptr
import desat

class OneStep:
    """x+ = A x + B1 u[t-1] + B2 u[t-2] + B0 u[t] in tangent coordinates (2 nv). Column order: state, u[t-1], u[t-2], u[t]. Optional rows: event margins and progress per substep."""
    def __init__(s, P): s.P, s.nv = P, P.m.nv; s.ns = 2 * s.nv; s.nz = s.ns + 3 * NJ; s.scale = np.concatenate([np.full(s.nv, 1.0), np.full(s.nv, 20.0), np.full(3 * NJ, 1.0)])
    def call(s, t, z, tg, rec=None):
        P = s.P; y = np.zeros(s.ns); z = np.ascontiguousarray(z); q = z.ctypes.data; D = C.c_void_p; P.nroll += .25
        P.L.one_step(C.byref(P.c), P.ma, P.da, C.byref(P.snaps[t]), D(q), D(q + 8 * s.ns), D(q + 8 * (s.ns + NJ)), ptr(tg + z[-NJ:]), C.byref(P.snaps[t + 1]), ptr(y), C.byref(rec.r) if rec is not None else None); return y
    def central(s, a, t, eps=1e-6, sub=None):
        """plain central differences, blind to events (the standard practice). sub: also returns the gradient of the progress after this substep, read off the same roll-outs"""
        tg = s.P.targets(a)[t]; J = np.zeros((s.ns, s.nz)); r, q = (None, None) if sub is None else (s.P.rec(4, "prog"), s.P.rec(4, "prog")); G = np.zeros(s.nz)
        for i in range(s.nz):
            z = np.zeros(s.nz); h = z[i] = eps * s.scale[i]; p = s.call(t, z, tg, r); z[i] = -h; J[:, i] = (p - s.call(t, z, tg, q)) / (2 * h)
            if sub is not None: G[i] = (r.prog[sub] - q.prog[sub]) / (2 * h)
        return J if sub is None else (J, G)
    def event(s, a, t, side, exact, low0, p2):
        """differences that keep the contact/stop pattern of the step. side [3, 14]: 0 both sides, +-1 only the direction in which the value has an effect.
        -> J, margins [4, nm], dM [4, nm, nz], dprog [4, nz], usable columns"""
        P = s.P; tg = P.targets(a)[t]; w = ("marg", "prog", "sigA", "sigB"); k = "sigB" if exact else "sigA"; r0, r = [P.rec(4, *w, low0=low0, p2=p2) for _ in range(2)]; y0 = s.call(t, np.zeros(s.nz), tg, r0); S = getattr(r0, k).copy()
        J, dM, dp, ok = np.zeros((s.ns, s.nz)), np.zeros((4, P.nm, s.nz)), np.zeros((4, s.nz)), np.zeros(s.nz, bool)
        for i in range(s.nz):
            sd = side.ravel()[i - s.ns] if i >= s.ns else 0
            for eps in (1e-5, 1e-6, 1e-7, 1e-8):
                g = []
                for sg in ((1, -1) if sd == 0 else (sd,)):
                    z = np.zeros(s.nz); h = z[i] = sg * eps * s.scale[i]; y = s.call(t, z, tg, r)
                    if (getattr(r, k) == S).all(): g.append(((y - y0) / h, (r.marg - r0.marg) / h, (r.prog - r0.prog) / h))
                if g:
                    if len(g) == 2:
                        n = [np.abs(x[0]).max() for x in g]
                        if max(n) > 3 * min(n) + 5: g = [g[int(np.argmin(n))]]                        # one side crossed a wheel facet inside the pattern: keep the smooth side
                    J[:, i], dM[:, :, i], dp[:, i] = [sum(x[q] for x in g) / len(g) for q in range(3)]; ok[i] = True; break
        return J, r0.marg.copy(), dM, dp, ok

def weights(P):
    """tracking weights (tangent coordinates + ring) and input weight; the same for all events"""
    nv, f = P.m.nv, P.freev; q = np.full(2 * nv + 2 * NJ, 1e-3); q[f:f + 3] = 30; q[f + 3:f + 6] = 16; q[P.dof] = 1; q[nv + f:nv + f + 3] = .25; q[nv + f + 3:nv + f + 6] = .02; q[nv + P.dof] = 6e-4; q[2 * nv:] = 0
    for v in range(nv):                                                                                # passive wheels: spin angle is irrelevant
        if not (f <= v < f + 6) and v not in P.dof: q[v] = 0; q[nv + v] = 1e-5
    return q, .05

def augment(J, ns):
    """state x and ring (u[t-1], u[t-2]) -> next; J columns: x, u1, u2, u0"""
    nx = ns + 2 * NJ; A, B = np.zeros((nx, nx)), np.zeros((nx, NJ)); A[:ns] = J[:, :nx]; B[:ns] = J[:, nx:]; B[ns:ns + NJ] = np.eye(NJ); A[ns + NJ:, ns:ns + NJ] = np.eye(NJ); return A, B

def lqr(P, Js):
    """gains K[t] (NJ x nx) along the linearised steps"""
    ns = 2 * P.m.nv; q, R = weights(P); V = np.diag(q) * 3; K = np.zeros((len(Js), NJ, len(q)))
    for t in range(len(Js) - 1, -1, -1):
        A, B = augment(Js[t], ns); H = R * np.eye(NJ) + B.T @ V @ B; K[t] = np.linalg.solve(H, B.T @ V @ A); V = np.diag(q) + A.T @ V @ (A - B @ K[t]); V = (V + V.T) / 2; V *= min(1, 1e6 / np.linalg.norm(V, 2))
    return K

def rollout(P, a, ff, K, lo, xoff=None, gain=1.0, clip=.5, frm=None, ref=None):
    """Closed loop around the stored reference run: actions a + ff - K (z - xoff), z = deviation from P.snaps. Returns the float32 tape actually applied (or None)."""
    n = lo + len(K); b = np.array(a[:n], dtype=np.float32); c = b.copy()
    if ff is not None: c[lo:n] += np.asarray(ff, dtype=np.float32)
    x = None if xoff is None else np.ascontiguousarray(xoff, dtype=float); s = P.L.roll_fb(C.byref(P.c), P.ma, P.da, C.byref(P.snaps[lo] if frm is None else frm), ptr(c), ptr(P.gpose), n, lo, n, C.cast(P.snaps if ref is None else ref, C.c_void_p), ptr(x) if x is not None else None, ptr(np.ascontiguousarray(K)), K.shape[2], gain, clip, ptr(b))
    return None if s or not np.isfinite(b).all() else b

def sides(P, a, lo, tol=2e-6):
    """direction in which each value of a desaturated tape has an effect (0 = both) and the admissible change"""
    l, h, use, act = desat.bounds(P, a); s = np.where(a <= l + tol, 1, 0) + np.where(a >= h - tol, -1, 0); s[use == 0] = 0; return s, l - a, h - a
