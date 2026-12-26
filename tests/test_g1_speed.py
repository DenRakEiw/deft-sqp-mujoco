"""Control method fd_ilqr_speed.   test_g1_speed.py [old g1_solvers.py]
same differences as central(), correct speed rows, nothing else active, no desaturation; optional: ms_sqp still takes the same steps as in an older version of the file"""
import importlib.util, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../src")
import numpy as np, g1_env as G, g1_solvers as S, g1_policy as C
from solvers import common
S.adapt(); P = S.prepare(G.Problem(201)); a, _ = C.start_tape(P); r = P.keep(a); a = np.array(a[:r.n], np.float32); O = S.OneStep(P)
for t in (3, r.n // 2, r.n - 1):
    J, m, dM, dp, ok = O.central_speed(a, t); assert np.array_equal(J, O.central(a, t)); e = dict(marg=np.zeros((4, S.NM)), prog=np.zeros(4), sig=[b""] * 4); O.call(t, None, a, None, e)
    assert np.array_equal(m[:, -29:], e["marg"][:, -29:]) and np.isinf(m[:, :-29]).all() and not dM[:, :-29].any(); X, dX, dY, dp2, _ = O.event(a, t, np.zeros((3, 29))); n = np.isclose(dM[:, -29:], dY[:, -29:], rtol=1e-3, atol=1e-2).mean(); print(f"step {t}: J equal to central(); speed rows agree with the event differences for {100 * n:.1f} % of entries"); assert n > .8
class Few(common.Job):
    def left(s): return 1. if s.iters < LIM or s.busy else 0.
    busy = property(lambda s: s.iters == LIM and len(s.act) < LIM)
def run(M, f, n):
    global LIM
    LIM = n; M.Job = Few; return f(S.prepare(G.Problem(201)), a, 1e9)
real = G.desat_g1; calls = []; G.desat_g1 = lambda *x, **k: (calls.append(1), real(*x, **k))[1]; seen = []; ric = S.MS.riccati
def spy(P_, Js, g, kl, C_, m, *x): seen.append((sum(len(q) for q in m), max([float(np.max(q)) for q in m if len(q)] or [0]))); return ric(P_, Js, g, kl, C_, m, *x)
S.MS.riccati = spy; o = run(S, S.fd_ilqr_speed, 6); S.MS.riccati = ric; G.desat_g1 = real; x = P.roll(o.a); assert not calls and x.ok and x.v == o.v; print(f"fd_ilqr_speed, 6 iterations: {o.hist[0][1]:.3f} -> {o.v:.3f} ticks, no desaturation, {seen[0][0]} to {max(q[0] for q in seen)} speed rows (largest margin {max(q[1] for q in seen):.2f} rad/s), share of steps with rows {o.info['rho']:.2f}"); assert 0 < max(q[1] for q in seen) < 6
if len(sys.argv) > 1:
    sp = importlib.util.spec_from_file_location("old", sys.argv[1]); old = importlib.util.module_from_spec(sp); sp.loader.exec_module(old); x, y = run(old, old.ms_sqp, 6), run(S, S.ms_sqp, 6); assert np.array_equal(x.a, y.a) and [h[1] for h in x.hist] == [h[1] for h in y.hist]; print(f"ms_sqp old = new after 6 iterations, bit for bit ({x.hist[0][1]:.3f} -> {x.v:.3f})")
