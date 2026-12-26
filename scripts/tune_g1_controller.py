"""Chooses the controller parameters by CMA-ES on development seeds (tune_g1_controller.py <restarts> <seconds>): finish on as many seeds as possible, then time. Evaluation seeds are not touched."""
import sys
from common_run import *
def cost(x, PP):
    import g1_controller as C
    v = [(r.v if r.ok else 600 + 400 * (1 - r.prog)) for r in (C.run(P, x)[0] for P in PP)]; return float(np.mean(v) + 1e3 * np.maximum(0, (np.abs(x - C.X0) / C.SC) - 5).sum())
def es(k, sec):
    import g1_env as G, g1_controller as C
    PP = [G.Problem(s) for s in range(201, 207)]; rng = np.random.default_rng([33, k]); N = len(C.X0); lam = 14; mu = 7; w = np.log(7.5) - np.log(np.arange(1, 8)); w /= w.sum(); w0 = [np.array([json.load(open(f))["params"][n] for n in C.NAMES]) for f in (C.FILE, C.FILE.replace(".json", "_smooth_08m.json")) if os.path.exists(f)] + [C.X0]; x = w0[k % len(w0)] + (.25 if len(w0) > 1 else .7) * C.SC * rng.standard_normal(N) * (k > 2); Cv = np.eye(N); sg = .6; best = (1e9, x); t = time.time()
    while time.time() - t < sec:
        L = np.linalg.cholesky(Cv + 1e-9 * np.eye(N)); Y = rng.standard_normal((lam, N)) @ L.T; F = np.array([cost(x + sg * C.SC * y, PP) for y in Y]); o = np.argsort(F); best = min(best, (F[o[0]], x + sg * C.SC * Y[o[0]]), key=lambda z: z[0]); y = w @ Y[o[:mu]]; x = x + sg * C.SC * y; Cv = .85 * Cv + .15 * (Y[o[:mu]].T * w) @ Y[o[:mu]]; sg *= np.exp(.25 * (np.mean(F[o[:3]] < best[0] + 5) - .3)); sg = min(sg, 1.2)
    R = [C.run(G.Problem(s), best[1])[0] for s in range(201, 221)]; return k, best[0], sum(r.ok for r in R), float(np.mean([r.v for r in R if r.ok] or [np.nan])), best[1].tolist()
if __name__ == "__main__":
    import g1_controller as C
    n, sec = int(sys.argv[1]), float(sys.argv[2]); R = sorted(pool([(es, (k, sec), {}) for k in range(n)], 3), key=lambda r: (-r[2], r[3]))
    for r in R: print(r[:4])
    b = R[0]; json.dump(dict(params=dict(zip(C.NAMES, b[4])), dev_seeds=[201, 220], dev_finished=b[2], dev_mean_time_s=b[3] * .005, restart=b[0]), open(C.FILE, "w"), indent=1)
