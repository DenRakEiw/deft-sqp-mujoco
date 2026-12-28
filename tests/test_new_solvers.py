"""Microduck control fd_ms, spline_ps, spline_cma, both hybrids and the work counter.   python tests/test_new_solvers.py [event ...]   (also collected by pytest)
fd_ms: never calls desat.desaturate, O.event or the event bookkeeping, rho = 0 only, no rows, action box +-FDMS["box"] rad, progress gradient = event-preserving one where no event is near; result equals its replay
ms_sqp: only the event path (unchanged function)      spline_ps: raw tape, prefix before the window untouched      hybrids: chained history, cap, budget, never worse than their first part; fd_ms_then_sa never touches event code"""
import os, sys, time
ROOT = os.path.dirname(os.path.abspath(__file__)) + "/.."; sys.path.insert(0, ROOT + "/src")
import numpy as np
import env_wrap as W, baselines as B, desat
from solvers import SOLVERS, ms_sqp as MS, spline_ps as SP, raw_search, tv_lqr as L, events as E
from solvers.common import FDMS
EVENTS = W.EVENTS

def problem(event, seed=201): a, _ = B.start_tape(event, seed); P = W.Problem(event, seed); r = P.keep(a); assert r.ok; return P, a[:r.n], r

class Spy:
    """counts calls of the listed functions and records the arguments of the subproblem"""
    def __enter__(s):
        s.n = {}; s.ric = []; s.old = [(o, k, getattr(o, k)) for o, k in ((desat, "desaturate"), (desat, "bounds"), (L, "sides"), (L.OneStep, "event"), (L.OneStep, "central"), (E, "discover"), (E, "Reference"), (E, "violation"), (MS, "riccati"))]
        for o, k, f in s.old: setattr(o, k, s.wrap(k, f))
        return s
    def wrap(s, k, f):
        def g(*x, **y):
            s.n[k] = s.n.get(k, 0) + 1
            if k == "riccati": P, Js, G, kl, C, m, w, rho, mu, l, h, *_ = x; s.ric.append((sum(map(len, m)), rho, float(np.min(l)), float(np.max(l)), float(np.min(h)), float(np.max(h))))
            return f(*x, **y)
        return g
    def __exit__(s, *x): [setattr(o, k, f) for o, k, f in s.old]

def check(o, P, start, budget):
    r = P.roll(o.a); assert r.ok and r.v == o.v <= start.v; t = [h[0] for h in o.hist]; assert t == sorted(t) and o.hist[0][1] == start.v and o.hist[-1][1] == o.v and o.cpu_s < budget + 8, (o.cpu_s, budget); st, ts = P.official(o.a); assert st == "finish" and abs(ts - W.tick(o.v) * W.TICK) < 1e-9

def fd_ms(event):
    P, a, r = problem(event)
    with Spy() as s: o = SOLVERS["fd_ms"](P, a, 6., 201)
    check(o, P, r, 6.); assert set(s.n) == {"central", "riccati"}, s.n; assert s.ric and all(q == (0, 0., -FDMS["box"], -FDMS["box"], FDMS["box"], FDMS["box"]) for q in s.ric)
    with Spy() as z: q = SOLVERS["ms_sqp"](P, a, 6., 201)
    assert z.n["event"] and z.n["desaturate"] and "central" not in z.n and {q[1] for q in z.ric} == {0., 1e2, 1e4}
    P.keep(a); O = L.OneStep(P); t = r.n - 1; k = int(np.floor(r.v - 1e-12)) % 4; J, G = O.central(a, t, sub=k); assert np.array_equal(J, O.central(a, t)); low = P.rec(4, "low"); d = O.event(a, t, np.zeros((3, 14)), False, np.zeros((4, max(1, len(P.fgeoms))), np.int32), None)[3][k]
    e = np.abs(G - d).max() / np.abs(d).max(); assert e < 1e-2, e; return f"fd_ms {o.iters} it, {100 * (1 - o.v / r.v):.2f} %, calls {s.n}; ms_sqp {q.iters} it, {100 * (1 - q.v / r.v):.2f} %; progress gradient differs by {e:.1e}"

def spline(event): return "; ".join(_spline(event, m, k) for m, k in (("spline_ps", dict(every=2)), ("spline_cma", dict(every=4))))
def _spline(event, name, opts):
    P, a, r = problem(event); seen = []; real = P.roll
    def roll(b, t0=0, **k): seen.append((np.asarray(b).copy(), t0)) if k.get("cap") else None; return real(b, t0, **k)
    P.roll = roll
    with Spy() as s: o = SOLVERS[name](P, a, 3., 201, **opts)
    del P.roll; check(o, P, r, 3.); assert not s.n, s.n; b, t0 = seen[0]; d = (b - a)[t0:]; assert np.array_equal(b[:t0], a[:t0]) and np.abs(d).max() > 0
    M = SP.basis(len(d), opts["every"]); x = np.linalg.lstsq(M, d, rcond=None)[0]; assert np.abs(M @ x - d).max() < 1e-5; return f"{name} {o.iters} it, {100 * (1 - o.v / r.v):.2f} %, increment lies in the span of {M.shape[1]} knots for {M.shape[0]} steps"

def counter(event):
    """physics steps: the kernel counter equals the steps implied by the roll-outs, and the history carries it"""
    P, a, r = problem(event); w = P.counted(); x = P.roll(a); y = P.counted(); assert y[0] - w[0] == 4 * x.n and y[1] - w[1] == x.n; P.roll(a, 10); assert P.counted()[0] - y[0] == 4 * (x.n - 10)
    n = [0]; real = P.roll
    def roll(b, t0=0, **k): q = real(b, t0, **k); n[0] += 4 * (q.n - t0); return q
    P.roll = roll; o = SOLVERS["raw_sa"](P, a, 3., 201); del P.roll; assert n[0] == o.sim_steps >= o.hist[-1][2] and [h[2] for h in o.hist] == sorted(h[2] for h in o.hist); return f"counter exact: {o.sim_steps} physics steps in 3 s"

def hybrid(event): return "; ".join(_hybrid(event, *x) for x in (("deft_then_sa", "deft"), ("fd_ms_then_sa", "fd")))
def _hybrid(event, name, tag):
    P, a, r = problem(event); got = []; real = raw_search.sa
    old = SOLVERS["raw_sa"]; SOLVERS["raw_sa"] = lambda P, b, bud, seed=0, **k: (got.append((b.copy(), bud)), real(P, b, bud, seed, **k))[1]
    try:
        with Spy() as s: o = SOLVERS[name](P, a, 9., 201, cap=5.)
    finally: SOLVERS["raw_sa"] = old
    assert ("event" in s.n and "desaturate" in s.n) == (tag == "deft") and ("central" in s.n) == (tag == "fd"), s.n; n = [h[2] for h in o.hist]; assert n == sorted(n) and n[-1] <= o.sim_steps
    check(o, P, r, 9.); i = o.info; assert P.roll(got[0][0]).v == i[tag + "_v"] >= o.v and abs(got[0][1] + i[tag + "_cpu_s"] - 9.) < 1e-9 and i[tag + "_cpu_s"] < 5. + 4; return f"{name} first part {100 * (1 - i[tag + '_v'] / r.v):.2f} % after {i[tag + '_cpu_s']:.1f} s, then {100 * (1 - o.v / r.v):.2f} % after {o.cpu_s:.1f} s"

try:
    import pytest
    @pytest.mark.parametrize("event", EVENTS)
    @pytest.mark.parametrize("part", (fd_ms, spline, counter, hybrid), ids=lambda f: f.__name__)
    def test_new_solvers(part, event): part(event)
except ImportError: pass
if __name__ == "__main__":
    for e in sys.argv[1:] or EVENTS: [print(f"{e}: {f(e)}", flush=True) for f in (fd_ms, spline, counter, hybrid)]
