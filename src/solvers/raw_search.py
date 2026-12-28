"""Derivative-free baselines on the raw action tape (no desaturation): CMA-ES with restarts, and coordinate pattern search + simulated annealing."""
import numpy as np
from .common import Job, score, WINDOWS
from env_wrap import NJ
import desat

def cma(P, a0, budget, seed=0, lam=12, windows=(8, 16, 32), sigma=(-1, -1), stall=20, **_):
    """(mu/mu_w, lambda)-CMA-ES (Hansen 2016, default constants) on the actions of a window, restarted with a new window and step size when it stalls.
    sigma: decades from which the first step size (rad) is drawn; stall: generations without improvement before a restart. Defaults: chosen on the development seeds (data/baseline_tuning.csv)"""
    s = Job(P, a0, budget); rng = np.random.default_rng([1, seed])
    mu = lam // 2; w = np.log((lam + 1) / 2) - np.log(np.arange(1, mu + 1)); w /= w.sum(); me = 1 / (w**2).sum()
    while s.left() > 0:
        M = int(rng.choice(windows)); hi = s.n if rng.random() < .5 else int(rng.integers(min(M + 1, s.n), s.n + 1)); lo = max(1, hi - M); N = (hi - lo) * NJ; s.iters += 1
        cs, cc = (me + 2) / (N + me + 5), (4 + me / N) / (N + 4 + 2 * me / N); c1 = 2 / ((N + 1.3)**2 + me); cm = min(1 - c1, 2 * (me - 2 + 1 / me) / ((N + 2)**2 + me)); ds = 1 + 2 * max(0, np.sqrt((me - 1) / (N + 1)) - 1) + cs; chi = np.sqrt(N) * (1 - 1 / (4 * N) + 1 / (21 * N * N))
        x, sg, Cv, B, D, ps, pc = s.a[lo:hi].astype(float).ravel(), 10**rng.uniform(*sigma), np.eye(N), np.eye(N), np.ones(N), np.zeros(N), np.zeros(N); start = s.v; last = 0; g = 0; b = s.a.copy()
        while s.left() > 0 and g - last < stall:
            g += 1; Y = (rng.standard_normal((lam, N)) * D) @ B.T; F = np.empty(lam)
            for i in range(lam):
                b[lo:hi] = (x + sg * Y[i]).reshape(-1, NJ); r = P.roll(b, lo, cap=s.v + 40); F[i] = score(P, r)
                if r.ok and r.v < s.v:
                    s.take(b); last = g
                if len(b) != s.n: break
            if len(b) != s.n: break                                          # one control step fewer: restart from the new tape
            o = np.argsort(F)[:mu]; y = w @ Y[o]; x = x + sg * y; ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * me) * (B @ ((B.T @ y) / D))
            h = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs)**(2 * g)) < (1.4 + 2 / (N + 1)) * chi; pc = (1 - cc) * pc + h * np.sqrt(cc * (2 - cc) * me) * y
            Cv = (1 - c1 - cm) * Cv + c1 * np.outer(pc, pc) + cm * (Y[o].T * w) @ Y[o]; sg *= np.exp(min(1, cs / ds * (np.linalg.norm(ps) / chi - 1)))
            if g % max(1, N // 40) == 0: q, B = np.linalg.eigh((Cv + Cv.T) / 2); D = np.sqrt(np.maximum(q, 1e-20))
            if sg < 1e-7: break
    return s.out()

def search(P, a0, budget, seed, use_desat, scale=(-2, -.5), temp=(-1, .5), cool=1e-3, block=5, rounds=8, anneal=1., windows=(8, 16, *WINDOWS), **_):
    """Rounds on random windows: Hooke-Jeeves sweeps with one step size per value and pattern moves, or annealing with random blocks. Identical with and without desaturation.
    scale, temp: decades of the first noise scale (rad) and temperature (ticks); cool: last / first temperature; block: longest changed block (steps); rounds: rounds per budget; anneal: share of annealing rounds. Defaults: chosen with raw_sa on the development seeds (data/baseline_tuning.csv)"""
    s = Job(P, a0, budget); rng = np.random.default_rng([2, seed]); s.info.update(fallbacks=0, desaturations=0)
    def clean():
        if not use_desat: return
        b, i = desat.desaturate(P, s.a); s.info["desaturations"] += 1; s.info["fallbacks"] += i["fallback"]; s.a = np.array(b); s.refresh()
    while s.left() > 0:
        clean(); s.iters += 1; M = int(rng.choice(windows)); hi = s.n if rng.random() < .6 else int(rng.integers(min(M + 1, s.n), s.n + 1)); lo = max(1, hi - M); n = s.n; t_end = s.used() + s.budget / rounds
        if rng.random() < anneal:                                            # annealing
            a, cur = s.a.copy(), s.v; best, vb = a.copy(), cur; T0 = 10**rng.uniform(*temp); sz = 10**rng.uniform(*scale); k = 0; t1 = s.used()
            while s.used() < t_end and s.left() > 0:
                f = (s.used() - t1) / (t_end - t1); T = T0 * cool**f; t = int(rng.integers(lo, hi)); W = int(rng.integers(1, block + 1)); b = a.copy(); q = b[t:min(t + W, hi)]
                q += (sz * 10**rng.uniform(-1.5, .5) * rng.standard_normal(q.shape) * (rng.random((1, NJ)) < rng.choice((.15, .5, 1.)))).astype(np.float32)
                r = P.roll(b, t, cap=cur + 3)
                if r.ok and (r.v < cur or rng.random() < np.exp(-(r.v - cur) / T)):
                    if r.n != n: vb, best = r.v, b; break
                    a, cur = b, r.v; P.keep(a, t)
                    if cur < vb: vb, best = cur, a.copy()
            s.refresh(); s.take(best) if vb < s.v else None
        else:                                                                # pattern search
            a, cur = s.a.copy(), s.v; st = np.full((n, NJ), 10**rng.uniform(-3.5, -1)); dead = 0
            while s.used() < t_end and s.left() > 0 and dead < 3 and s.n == n:
                a1, c1 = a.copy(), cur
                for t in range(hi - 1, lo - 1, -1):
                    hit = False
                    for j in rng.permutation(NJ):
                        ok = False
                        for sg in (1, -1):
                            x = a[t, j]; a[t, j] = np.float32(x + sg * st[t, j])
                            if a[t, j] == x: continue
                            r = P.roll(a, t, cap=cur)
                            if r.ok and r.v < cur: cur = r.v; ok = hit = True; st[t, j] *= 1.8 * sg; break
                            a[t, j] = x
                        if not ok: st[t, j] *= .45
                        if abs(st[t, j]) < 1e-5: st[t, j] = 10**rng.uniform(-3, -.5)
                    if hit: P.keep(a, t)
                    if s.left() <= 0: break
                d, al = a - a1, 1.0
                for _ in range(8):
                    b = (a + al * d).astype(np.float32); r = P.roll(b, lo, cap=cur)
                    if r.ok and r.v < cur: a, cur = b, r.v; al *= 1.6; P.keep(a, lo)
                    else: al *= .4
                dead = dead + 1 if c1 - cur < 1e-3 else 0
                if cur < s.v: s.take(a); a = s.a.copy()
            s.refresh()
    return s.out()

def sa(P, a0, budget, seed=0, **k): return search(P, a0, budget, seed, False, **k)
