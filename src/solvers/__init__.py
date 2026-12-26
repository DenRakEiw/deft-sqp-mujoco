"""Uniform interface: SOLVERS[name](P, a0, budget_s, seed, **opts) -> common.Out. All receive the same finishing start tape and the same CPU-time budget."""
import functools
from . import raw_search, desat_search, fd_ilqr, event_lp, ms_sqp
def hybrid(P, a0, budget, seed=0, **k):
    """half the budget plain iLQR, half event LP with the exact contact rules on its result"""
    x = fd_ilqr.solve(P, a0, budget / 2, seed); y = event_lp.solve(P, x.a, budget - x.cpu_s, seed, exact=True); y.hist = x.hist + [(t + x.cpu_s, v) for t, v in y.hist]; y.cpu_s += x.cpu_s; y.iters += x.iters; y.rollouts += x.rollouts; y.info["ilqr_v"] = x.v; return y

SOLVERS = {
    "raw_cma": raw_search.cma, "raw_sa": raw_search.sa, "fd_ilqr": fd_ilqr.solve, "desat_sa": desat_search.sa,
    "event_lp_naive": functools.partial(event_lp.solve, exact=False), "event_lp_exact": functools.partial(event_lp.solve, exact=True), "ms_slp": functools.partial(ms_sqp.solve, sub="lp"), "ms_sqp": ms_sqp.solve,
    "ilqr_then_lp": hybrid,
}
