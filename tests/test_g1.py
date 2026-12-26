"""G1: snapshot replay, exact desaturation and the one-step chain.   test_g1.py desat|inward|replay|chain"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../src")
import numpy as np, mujoco, g1_env as G, g1_solvers as S
if os.environ.get("G1_START") == "gait": import g1_controller as C      # needs G1_SPEED=2: the hand-written gait turns the knees faster than their motors are rated
else: import g1_policy as C
def replay():
    for s in range(201, 206):
        P = G.Problem(s); a, _ = C.start_tape(P); r = P.keep(a); (x, p) = G.trace(P, a); assert r.ok
        for t in (3, r.n // 2, r.n - 2): q = P.roll(a, t); assert (q.v, q.n) == (r.v, r.n), (s, t, q, r)
    print("snapshot replay exact on 5 seeds (15 restarts)")
def desat():
    o = []; rng = np.random.default_rng(0)
    for s in range(201, 211):
        P = G.Problem(s); a, _ = C.start_tape(P); a = a[:P.roll(a).n]
        for sg in (0, .1, .5): b = (a + sg * rng.standard_normal(a.shape)).astype(np.float32); c, i = G.desat_g1(P, b); assert i["difference"] == 0.0 and not i["fallback"], (s, sg, i); j = G.desat_g1(P, c)[1]; o.append((sg, i["dead"], j["dead"], i["saturated"], j["saturated"]))
    o = np.array(o); print("max_state_diff == 0.0 on 30 tapes"); [print(f"  noise {sg}: values at the torque limit in every substep {x[1]:.3f} -> {x[2]:.3f} (must stay), saturated substeps {x[3]:.3f} -> {x[4]:.3f}") for sg in (0, .1, .5) for x in [o[o[:, 0] == sg].mean(0)]]
def inward():
    """values without effect react to a small inward step only after desaturation"""
    rng = np.random.default_rng(0); raw, new = [], []
    for s in (201, 202, 203):
        P = G.Problem(s); a, _ = C.start_tape(P); a = a[:P.roll(a).n]; b = (a + .5 * rng.standard_normal(a.shape)).astype(np.float32); b = b[:P.roll(b).n]; lo, hi, use, act, _ = G.desat_bounds(P, b); c, i = G.desat_g1(P, b); assert i["difference"] == 0.0 and not i["fallback"]
        D = np.argwhere((act == 0) & (use > 0)); D = D[rng.permutation(len(D))[:25]]
        for x, o in ((b, raw), (c, new)):
            e = G.trace(P, x)[1]
            for t, j in D: y = x.copy(); y[t, j] += np.float32(-1e-4 if b[t, j] >= hi[t, j] else 1e-4); d = G.trace(P, y)[1]; o.append(d.shape != e.shape or not np.array_equal(d, e))
    assert raw and not any(raw) and all(new), (np.mean(raw), np.mean(new)); print(f"{len(raw)} values without effect: react to an inward step of 1e-4 rad raw {np.mean(raw):.2f}, desaturated {np.mean(new):.2f}")
def chain(seed=201):
    """linearised chain over M steps against the simulator for a small change of the first action"""
    P = S.prepare(G.Problem(seed)); a, _ = C.start_tape(P); a = G.desat_g1(P, a[:P.roll(a).n])[0]; r = P.keep(a); O = S.OneStep(P); side = S.sides(P, a)[0]; n = r.n; ns = O.ns; E = {}; lo = n - 25
    Js = [O.event(a, t, np.stack([side[t - 1], side[t - 1] * 0, side[t]]))[0] for t in range(lo, n - 1)]; Jc = [O.central(a, t) for t in range(lo, n - 1)]; rng = np.random.default_rng(1)
    for M in (4, 8, 16, 24):
        for nm, J in (("event", Js), ("central", Jc)):
            e = []
            for k in range(12):
                du = 1e-7 * np.abs(rng.standard_normal(G.NU)); sd = side[n - 1 - M]; du = du * np.where(sd == 0, 1, sd); x = np.zeros(ns); u = np.zeros((M + 1, G.NU)); u[0] = du; t0 = n - 1 - M
                for t in range(M): z = np.concatenate([x, u[t - 1] if t else u[0] * 0, u[0] * 0, u[t]]); x = J[t0 - lo + t] @ z
                m, d = P.m, P.d; out = []
                for sc in (0, 1):
                    mujoco.mj_setState(m, d, P.snaps[t0], G.STATE); p = P.target(a[t0 - 1])
                    for t in range(M):
                        q = P.target(a[t0 + t]) + sc * u[t]
                        for i in range(4): d.ctrl[:] = p if i < P.lag[t0 + t] else q; mujoco.mj_step(m, d)
                        p = q
                    out.append(d.qpos[0])
                e.append(abs(x[0] - (out[1] - out[0])) / max(abs(out[1] - out[0]), 1e-14))
            E[M, nm] = np.median(e)
    if seed != 201: return [dict(seed=seed, steps=k[0], differences=k[1], median_relative_error=float(v)) for k, v in E.items()]
    print("relative chain error of the pelvis position (median of 12):", {k: float(f"{v:.2g}") for k, v in E.items()})
if __name__ == "__main__": [globals()[k]() for k in sys.argv[1:] or ("replay", "desat", "inward", "chain")]
