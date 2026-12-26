"""Control method fd_ms on one hand (HAND=faive for the Faive Hand).   test_hand_control.py [old shadow_solvers.py]
uses exactly the differences of central(), no rows, rho = 0 only, no desaturation; optional: ms_sqp still takes the same steps as in an older version of the file"""
import importlib.util, os, sys
ROOT = os.path.dirname(os.path.abspath(__file__)) + "/.."; sys.path[:0] = [ROOT + "/src", ROOT + "/scripts"]
import numpy as np
from solvers import common
import run_shadow_manipulation as M
LIM = 3
def few(mod, f):
    """LIM full iterations: the clock says stop at the head of the loop only"""
    H, S, P, a, i, r = M.setup(201)
    if mod is not S: mod.adapt(P)
    class J(common.Job):
        def left(s): return 0. if s.iters == LIM and sys._getframe(1).f_lineno == head else 1.
    import inspect; src, n0 = inspect.getsourcelines(mod.ms_sqp); head = n0 + next(k for k, l in enumerate(src) if "while s.left()" in l); mod.Job = J; return S, P, a, f(mod)(P, a, 1e9)
import shadow_env as H, shadow_solvers as S
real = H.desat_shadow; calls = []; seen = []; ric = S.MS.riccati; cen = S.OneStep.central; ev = S.OneStep.event; used = []
def spy(P, Js, G, kl, C, m, w, rho, mu, l, h, *x): seen.append((sum(len(q) for q in m), rho, float(np.min(l)), float(np.max(h)))); return ric(P, Js, G, kl, C, m, w, rho, mu, l, h, *x)
S.MS.riccati = spy; S.OneStep.central = lambda s, *x, **k: (used.append("c"), cen(s, *x, **k))[1]; S.OneStep.event = lambda s, *x, **k: (used.append("e"), ev(s, *x, **k))[1]; H.desat_shadow = lambda *x, **k: (calls.append(1), real(*x, **k))[1]
_, P, a, o = few(S, lambda m: m.fd_ms); S.MS.riccati, S.OneStep.central, S.OneStep.event, H.desat_shadow = ric, cen, ev, real; x = P.roll(o.a)
assert x.ok and x.v == o.v and not calls and set(used) == {"c"} and all(q == (0, 0., -1., 1.) for q in seen) and o.iters == LIM; print(M.NAME, f"fd_ms, {LIM} iterations: {1000 - o.hist[0][1]:.2f} -> {1000 - o.v:.2f} deg; {len(used)} central steps, no event differences, no rows, rho = 0, box +-1 rad, no desaturation")
if len(sys.argv) > 1:
    sp = importlib.util.spec_from_file_location("old", sys.argv[1]); old = importlib.util.module_from_spec(sp); sp.loader.exec_module(old); p, q = few(old, lambda m: m.ms_sqp)[3], few(S, lambda m: m.ms_sqp)[3]
    assert np.array_equal(p.a, q.a) and [h[1] for h in p.hist] == [h[1] for h in q.hist] and p.iters == q.iters; print(M.NAME, f"ms_sqp old = new after {LIM} iterations, bit for bit ({1000 - p.hist[0][1]:.2f} -> {1000 - p.v:.2f} deg)")
