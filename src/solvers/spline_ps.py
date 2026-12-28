"""Predictive sampling with a spline parametrisation, in the style of Howell et al. (2022): Gaussian noise on the knots of a cubic spline, the best roll-out replaces the nominal tape.
Differences to the original, which replans online: the spline describes an increment on the full action tape (so the start tape is kept exactly), it covers a tail window before the finish, and the noise scale adapts.
The function is the same for all robots; the constants were chosen on development seeds 201..204 only (scripts/tune_baselines.py, data/baseline_tuning.csv)."""
import functools
import numpy as np
from scipy.interpolate import CubicSpline
from .common import Job, WINDOWS, score

@functools.cache
def basis(N, every):
    """[N, knots]: values of the cubic spline (not-a-knot ends) at the N control steps per unit knot value; one knot every `every` steps, the last one on the last step"""
    n = max(2, int(np.ceil((N - 1) / every)) + 1); x = np.linspace(0, max(N - 1, 1), n); return CubicSpline(x, np.eye(n), bc_type="not-a-knot" if n > 3 else "natural")(np.arange(N))

def solve(P, a0, budget, seed=0, every=4, lam=32, sigma0=.1, windows=WINDOWS, spread=.5, shrink=.8, **_):
    """every: control steps per knot; lam: candidates per iteration; sigma0: first noise scale (rad); spread: every candidate draws its own scale within 10^+-spread of the current one;
    success: the scale of the winner becomes the current one, failure: times shrink; below 1e-5 rad it restarts at sigma0. One scale per window length."""
    s = Job(P, a0, budget); rng = np.random.default_rng([5, seed]); sg = {M: sigma0 for M in windows}; nu = s.a.shape[1]; s.info.update(accepted=0, restarts=0)
    while s.left() > 0:
        M = windows[s.iters % len(windows)]; s.iters += 1; lo = s.window(M); B = basis(s.n - lo, every); best = None; cap = s.v
        for _i in range(lam):
            if s.left() <= 0: break
            z = sg[M] * 10**rng.uniform(-spread, spread); b = s.a.copy(); b[lo:] += (B @ (z * rng.standard_normal((B.shape[1], nu)))).astype(np.float32); r = P.roll(b, lo, cap=cap)
            if r.ok and r.v < cap: cap = r.v; best = b, z
        if best is not None and s.take(best[0]): sg[M] = best[1]; s.info["accepted"] += 1
        else: sg[M] *= shrink
        if sg[M] < 1e-5: sg[M] = sigma0; s.info["restarts"] += 1
    s.info["sigma"] = {str(M): v for M, v in sg.items()}; return s.out()

def cma(P, a0, budget, seed=0, every=4, lam=12, sigma0=.1, windows=WINDOWS, stall=20, shrink=.5, **_):
    """CMA-ES on exactly the parameters of solve(): knots of a cubic spline increment over the same tail windows in the same order. It separates the parametrisation from the search rule.
    Update equations and constants are those of raw_search.cma. A window is left after `stall` generations without improvement; its first step size (one per window length) is then multiplied by `shrink`, and restarts at sigma0 below 1e-5 rad."""
    s = Job(P, a0, budget); rng = np.random.default_rng([6, seed]); nu = s.a.shape[1]; S0 = {M: sigma0 for M in windows}; s.info.update(generations=0, restarts=0)
    mu = lam // 2; w = np.log((lam + 1) / 2) - np.log(np.arange(1, mu + 1)); w /= w.sum(); me = 1 / (w**2).sum()
    while s.left() > 0:
        M = windows[s.iters % len(windows)]; s.iters += 1; lo = s.window(M); hi = s.n; K = basis(hi - lo, every); N = K.shape[1] * nu
        cs, cc = (me + 2) / (N + me + 5), (4 + me / N) / (N + 4 + 2 * me / N); c1 = 2 / ((N + 1.3)**2 + me); cm = min(1 - c1, 2 * (me - 2 + 1 / me) / ((N + 2)**2 + me)); ds = 1 + 2 * max(0, np.sqrt((me - 1) / (N + 1)) - 1) + cs; chi = np.sqrt(N) * (1 - 1 / (4 * N) + 1 / (21 * N * N))
        base = s.a.astype(float); x, sg, Cv, B, D, ps, pc = np.zeros(N), S0[M], np.eye(N), np.eye(N), np.ones(N), np.zeros(N), np.zeros(N); v0 = s.v; last = g = 0; b = s.a.copy()
        while s.left() > 0 and g - last < stall:
            g += 1; Y = (rng.standard_normal((lam, N)) * D) @ B.T; F = np.empty(lam)
            for i in range(lam):
                b[lo:hi] = base[lo:hi] + K @ (x + sg * Y[i]).reshape(-1, nu); r = P.roll(b, lo, cap=s.v + 40); F[i] = score(P, r)
                if r.ok and r.v < s.v:
                    s.take(b); last = g
                if len(b) != s.n: break
            if len(b) != s.n: break                                          # one control step fewer: restart from the new tape
            o = np.argsort(F)[:mu]; y = w @ Y[o]; x = x + sg * y; ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * me) * (B @ ((B.T @ y) / D))
            h = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs)**(2 * g)) < (1.4 + 2 / (N + 1)) * chi; pc = (1 - cc) * pc + h * np.sqrt(cc * (2 - cc) * me) * y
            Cv = (1 - c1 - cm) * Cv + c1 * np.outer(pc, pc) + cm * (Y[o].T * w) @ Y[o]; sg *= np.exp(min(1, cs / ds * (np.linalg.norm(ps) / chi - 1)))
            if g % max(1, N // 40) == 0: q, B = np.linalg.eigh((Cv + Cv.T) / 2); D = np.sqrt(np.maximum(q, 1e-20))
            if sg < 1e-7: break
        s.info["generations"] += g
        if s.v >= v0: S0[M] *= shrink
        if S0[M] < 1e-5: S0[M] = sigma0; s.info["restarts"] += 1
    s.info["sigma"] = {str(M): v for M, v in S0.items()}; return s.out()
