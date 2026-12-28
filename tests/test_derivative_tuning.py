"""The tuning protocol of the derivative-based solvers: same grid for DEFT-SQP and its control, passing the constants explicitly changes nothing, every constant reaches the solver."""
import os, sys
import numpy as np, pytest
R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); sys.path[:0] = [R + "/src", R + "/scripts"]
import tune_baselines as U
from solvers import common as C

def test_grid_is_symmetric():
    assert U.BASE["ms_sqp"] == U.BASE["fd_ms"] and U.ONE["ms_sqp"] == U.ONE["fd_ms"]
    for m in U.BASE: assert len(U.stage(m, 1)) == 10 and len({U.name(m, c) for c in U.stage(m, 1)}) == 10
    for m in U.DERIV:
        for c in U.ONE[m]: (k, v), = c.items(); assert k in U.BASE[m] and v != U.BASE[m][k]
def test_three_times_further_out():
    assert U.further("ms_sqp", dict(mu0=1e-1)) == dict(mu0=.3) and U.further("fd_ilqr", dict(clip=1.5)) == dict(clip=4.5) and U.further("fd_ms", dict(box=.25)) == dict(box=.0833) and U.further("ms_sqp", dict(windows=[48, 96])) is None

def run(m, monkeypatch, **k):
    """three iterations of a solver on the sprint: the clock is replaced by an iteration count, so that the result does not depend on the speed of the machine"""
    import env_wrap as W, baselines as B
    from solvers import SOLVERS
    monkeypatch.setattr(C.Job, "left", lambda s: 1. if s.iters < 3 or not getattr(s, "over", False) else 0.); a, _ = B.start_tape("sprint-2m", 201); P = W.Problem("sprint-2m", 201); r = P.roll(a); w = C.Job.window
    def window(s, M):
        if s.iters >= 3: s.over = True
        return w(s, M)
    monkeypatch.setattr(C.Job, "window", window); o = SOLVERS[m](P, a[:r.n], 1e9, 201, **k); return [h[1:] for h in o.hist], o.v
@pytest.mark.parametrize("m,d", [("ms_sqp", C.DEFT), ("fd_ms", C.FDMS), ("fd_ilqr", C.ILQR)])
def test_defaults_and_changes(m, d, monkeypatch):
    a = run(m, monkeypatch, windows=(8,)); assert a == run(m, monkeypatch, **{**d, "windows": (8,)}); assert len(a[0]) > 1
    for k in d:
        if k != "windows": assert run(m, monkeypatch, **{"windows": (8,), k: d[k] * .01}) != a, k
