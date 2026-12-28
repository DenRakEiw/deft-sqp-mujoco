"""Uniform interface: SOLVERS[name](P, a0, budget_s, seed, **opts) -> common.Out. All receive the same finishing start tape and the same CPU-time budget."""
import functools
from . import raw_search, desat_search, fd_ilqr, event_lp, ms_sqp, spline_ps
def chain(x, y, **info):
    """joins two consecutive runs: y started from the result of x"""
    y.hist = x.hist + [(t + x.cpu_s, v, n + x.sim_steps) for t, v, n in y.hist]; y.cpu_s += x.cpu_s; y.iters += x.iters; y.rollouts += x.rollouts; y.sim_steps += x.sim_steps; y.forwards += x.forwards; y.info.update(info); return y
def hybrid(P, a0, budget, seed=0, **k):
    """half the budget plain iLQR, half event LP with the exact contact rules on its result"""
    x = fd_ilqr.solve(P, a0, budget / 2, seed); return chain(x, event_lp.solve(P, x.a, budget - x.cpu_s, seed, exact=True), ilqr_v=x.v)
def then_sa(first, tag, P, a0, budget, seed=0, cap=None, **k):
    """`first` until it stops by itself or has used `cap` seconds (30 s for budgets up to 60 s, otherwise 60 s), then raw_sa (with its tuned constants) on its result for the rest of the budget"""
    x = first(P, a0, min(budget, (30. if budget <= 60 else 60.) if cap is None else cap), seed); y = chain(x, SOLVERS["raw_sa"](P, x.a, budget - x.cpu_s, seed), **{tag + "_v": x.v, tag + "_cpu_s": x.cpu_s, tag + "_iters": x.iters, "fallbacks": x.info.get("fallbacks")}); y.active = x.active; return y

SOLVERS = {
    "raw_cma": raw_search.cma, "raw_sa": raw_search.sa, "fd_ilqr": fd_ilqr.solve, "desat_sa": desat_search.sa,
    "event_lp_naive": functools.partial(event_lp.solve, exact=False), "event_lp_exact": functools.partial(event_lp.solve, exact=True), "ms_slp": functools.partial(ms_sqp.solve, sub="lp"), "ms_sqp": ms_sqp.solve,
    "ilqr_then_lp": hybrid,   # FD-iLQR, then event LP (not DEFT-SQP)
    "fd_ms": ms_sqp.solve_fd, "spline_ps": spline_ps.solve, "spline_cma": spline_ps.cma,
    "deft_then_sa": functools.partial(then_sa, ms_sqp.solve, "deft"), "fd_ms_then_sa": functools.partial(then_sa, ms_sqp.solve_fd, "fd"),   # the second one is the control without any event handling in the first phase
}
