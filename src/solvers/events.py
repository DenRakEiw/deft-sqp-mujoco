"""Event bookkeeping shared by event_lp and ms_sqp: which geoms and pairs to track, reference features of the exact contact rules, constraint rows, traffic light, back-off."""
import ctypes as C
import numpy as np, mujoco
import ccd_exact as Q
from env_wrap import P_, Pair2, ptr

RANGE = {0: .25, 1: .02, 2: .004, 3: .004, 4: .01, 5: .05}   # margins farther away than this from their switching point get no row (rad or m, by row kind)
RHO = 1.0                                                      # hinge price: metres of progress per metre of missing clearance

def discover(P, a, n, lo, rng, extra=30):
    """tracks floor clearance of every geom that comes near the floor and every pair of geoms that touches in the run or in slightly disturbed copies"""
    pairs, low = set(), set()
    P.set_events([g for g in range(P.ncourse0) if P.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and P.m.geom_contype[g] | P.m.geom_conaffinity[g]], [])
    for i in range(extra + 1):
        b = a.copy(); t = lo if i == 0 else int(rng.integers(lo, n))
        if i: b[t] += (10**rng.uniform(-4, -1.5) * rng.standard_normal(b.shape[1])).astype(np.float32)
        r = P.rec(4 * (n - t), "marg", "con", "ncon"); x = P.roll(b, t, t1=n, rec=r); k = 4 * (min(x.n, n) - t); f = r.marg[:k, 2 * P.nlim::3]; low |= {P.fgeoms[g] for g in np.flatnonzero(f.min(0) < .02)}
        for z in range(k):
            for g1, g2, *_ in r.con[z, :r.ncon[z]]:
                g1, g2 = int(g1), int(g2)
                if max(g1, g2) < P.ncourse0: pairs.add((g1, g2))
    P.set_events(sorted(low), sorted(pairs))

class Reference:
    """Reference run of tape a from step lo to the finish: margins, signatures, contact features (exact mode) and the light margin."""
    def __init__(s, P, a, n, lo, exact):
        s.P, s.lo, s.n, s.exact = P, lo, n, exact; N = 4 * (n - lo); r = P.rec(N, "marg", "low", "sigA", "sigB", "prog", "qpos"); x = P.roll(a, lo, rec=r); s.v = x.v; s.kT = int(np.floor(x.v - 1e-12)) + 4 * P.NS - 4 * lo   # substep (from lo) in which the line is crossed
        s.low = r.low.copy(); s.p2 = None; s.multi = {}
        if exact and P.pairs:
            s.p2 = (Pair2 * (N * len(P.pairs)))(); d = mujoco.MjData(P.m); R = Q.Rules(P.m); off = 2 * P.nlim + 3 * len(P.fgeoms)
            for k, i in np.argwhere(r.marg[:, off::2] < 0):
                d.qpos[:] = r.qpos[k]; mujoco.mj_kinematics(P.m, d); o = R.row(d, *P.pairs[i])
                if o: z = s.p2[int(k) * len(P.pairs) + int(i)]; z.kind = o[0]; z.e[:] = list(o[1]); z.n[:] = list(o[2])
        s.r = P.rec(N, "marg", "low", "sigA", "sigB", "prog", "qpos", low0=s.low, p2=s.p2); P.roll(a, lo, rec=s.r); s.m0 = s.r.marg[:s.kT + 1].copy(); s.sig = (s.r.sigB if exact else s.r.sigA)[:s.kT + 1].copy(); s.x0 = s.r.prog[s.kT]; s.dx = s.x0 - s.r.prog[s.kT - 1]; s.li0 = s.light(s.r.qpos, s.kT)
        s._l = s.low.ctypes.data; s._p = C.addressof(s.p2) if s.p2 is not None else None; s.buf = P.rec(N, "marg", "sigA", "sigB", "prog", "qpos")
        k, m = P.kind, s.m0; near = np.zeros(m.shape, bool)
        for q, w in RANGE.items():
            if q in (2, 3, 5) and not exact: continue
            near[:, k == q] = np.abs(m[:, k == q]) < w
        fl = 2 * P.nlim
        for g in range(len(P.fgeoms)): near[:, [fl + 3 * g + 1, fl + 3 * g + 2]] &= (m[:, fl + 3 * g] < 0)[:, None]          # plane-mesh rules only matter while the geom touches
        s.sel = np.argwhere(near); s.ir, s.ic = s.sel.T; s.s = np.where(m[s.ir, s.ic] < 0, -1.0, 1.0); s.rk = k[s.ic]
    def buffer(s, t):
        """record object for a roll-out that starts at step t >= lo (same reference features)"""
        o = 4 * (t - s.lo); s.buf.r.low0 = P_(s._l + 4 * o * len(s.P.fgeoms)); s.buf.r.p2 = P_(s._p + o * len(s.P.pairs) * C.sizeof(Pair2)) if s._p else None; return s.buf, o
    def light(s, qpos, kmax, o=0):
        """tolerance minus distance from the marked point after every watched step (red light)"""
        P = s.P
        if not P.reds: return np.zeros(0)
        L = []; f = P.freeq
        for g in s.watched():
            k = 4 * (g + 1 + P.NS - s.lo) - o; w = P.mf.lights.tolerance_m
            p = qpos[k, f:f + 2] if k >= 0 else s.r.qpos[k + o, f:f + 2]; km = 4 * (s.markof[g] + 1 + P.NS - s.lo); q = qpos[km - o, f:f + 2] if km - o >= 0 else s.r.qpos[km, f:f + 2] if km >= 0 else P_mark(P, s.lo); L.append(w - np.hypot(*(p - q)))
        return np.array(L)
    def watched(s):
        if not hasattr(s, "_w"):
            P = s.P; s._w, s.markof, mk = [], {}, None
            for g in range(P.max_steps if P.reds else 0):
                k = 4 * (g + 1 + P.NS - s.lo)
                if P.mark[g]: mk = g
                elif P.watch[g] and 0 < k <= s.kT: s._w.append(g); s.markof[g] = mk
        return s._w

def P_mark(P, lo): return np.array(P.snaps[lo].mark[:])

def backoff(R, bk, floor):
    """(hard, wanted) signed margin per row. Open rows (clearance, distance to a stop) should reach bk (hinge); every row must keep its side by `floor`."""
    m = R.m0[R.ir, R.ic] * R.s; hard = np.minimum(floor, .5 * np.abs(m)); open_ = (R.s > 0) & np.isin(R.rk, (0, 1, 4)); return hard, np.where(open_, bk, 0.0), open_

def violation(R, marg, bk):
    """sum of missing clearance (m, rad) of the open rows"""
    if bk < 1e-7: return 0.0
    m = marg[R.ir, R.ic] * R.s; o = (R.s > 0) & np.isin(R.rk, (0, 1, 4)); return float(np.maximum(0, bk - np.maximum(m[o], 0)).sum())
