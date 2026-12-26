"""Shadow Hand (HAND=faive: Faive Hand P0): measuring gap, snapshot replay, exact desaturation, one-step chain.   test_shadow.py gap|replay|desat|chain"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../src")
import numpy as np, mujoco, shadow_env as H, shadow_solvers as S
if os.environ.get("HAND") == "faive": import faive_env, faive_controller as C; Problem = faive_env.Problem
else: import shadow_controller as C; Problem = H.Problem
def tapes(P, rng, sg=(0, .1, .4)):
    a, _ = C.start_tape(P); return [(g, (a + g * rng.standard_normal(a.shape)).astype(np.float32)) for g in sg]
def gap():
    """the model that measures open distances must not touch the physics and has to agree with its contact list"""
    rng = np.random.default_rng(0); E = []
    for s in range(201, 206):
        P = Problem(s)
        for g, a in tapes(P, rng):
            r, x = H.trace(P, a); Y = []; e = []; last = [P.snaps[0][1:1 + P.m.nq].copy()]
            def rec(k, d):
                D = P.distances(last[0]); t = {P.pair[b if a_ == P.obj else a_]: y for (a_, b), y in zip(d.contact.geom[:d.ncon], d.contact.dist[:d.ncon] - d.contact.includemargin[:d.ncon]) if P.obj in (a_, b)}; e.extend(abs(D[q] - y) for q, y in t.items()); e.extend(max(0., -D[q]) for q in range(len(D)) if q not in t); last[0] = d.qpos.copy(); Y.append(np.concatenate([d.qpos, d.qvel, d.actuator_force]))
            q = P.roll(a, rec=rec); assert q == r and np.abs(np.array(Y) - x).max() == 0.; E.extend(e)
    print(f"measuring leaves 15 runs bitwise unchanged; distances agree with the contact list: median {np.median(E):.1e} m, 99 % {np.percentile(E, 99):.1e} m, max {max(E):.1e} m of {len(E)}")
def replay():
    for s in range(201, 206):
        P = Problem(s); a, _ = C.start_tape(P); r = P.keep(a); assert r.ok
        for t in (3, 20, 38): q = P.roll(a, t); assert q == r, (s, t, q, r)
    print("snapshot replay exact on 5 seeds (15 restarts)")
def desat():
    o = []; rng = np.random.default_rng(0)
    for s in range(201, 211):
        P = Problem(s)
        for g, a in tapes(P, rng): b, i = H.desat_shadow(P, a); assert i["difference"] == 0. and not i["fallback"], (s, g, i); (x, p), (y, q) = H.trace(P, a), H.trace(P, b); assert np.abs(p[:, :P.m.nq + P.m.nv] - q[:, :P.m.nq + P.m.nv]).max() == 0.; j = H.desat_shadow(P, b)[1]; o.append((g, i["dead"], i["ctrl_saturated"], i["force_saturated"], (np.abs(a - b) > 1e-6).mean()))
    o = np.array(o); print("max|dqpos| == max|dqvel| == 0.0 on 30 tapes"); [print(f"  noise {g}: dead {x[1]:.3f}, beyond ctrlrange {x[2]:.3f}, at forcerange {x[3]:.3f}, moved {x[4]:.3f}") for g in (0, .1, .4) for x in [o[o[:, 0] == g].mean(0)]]
FLOOR = 1e-11
def chain(seed=201, size=1e-7):
    """linearised chain over M steps against the simulator: final angle after a small change of one command vector. Changes that move the final angle by less than FLOOR (rounding is about 1e-13 rad) carry no slope and are left out; `used` counts the rest"""
    P = Problem(seed); S.adapt(P); S.prepare(P); a, _ = C.start_tape(P); a = H.desat_shadow(P, a)[0]; r = P.keep(a); O = S.OneStep(P); side = S.sides(P, a)[0]; ns = O.ns; lo = H.T - 24; rng = np.random.default_rng(1); out = []
    Js = {"event": [O.event(a, t, side[t])[0] for t in range(lo, H.T)], "central": [O.central(a, t) for t in range(lo, H.T)]}
    for M in (4, 8, 16, 24):
        t0 = H.T - M; e = {k: [] for k in Js}
        for k in range(12):
            du = size * np.abs(rng.standard_normal(NU := P.nu)) * (side[t0] == 0); y = []
            for sc in (0, 1):
                mujoco.mj_setState(P.m, P.d, P.snaps[t0], H.STATE)
                w = 0.
                for t in range(t0, H.T): q = P.d.qpos[P.oq + 3:P.oq + 7].copy(); P.d.ctrl[:] = a[t] + (sc * du if t == t0 else 0); mujoco.mj_step(P.m, P.d, nstep=H.DEC); w += H.turn(P.d.qpos[P.oq + 3:P.oq + 7], q)
                y.append(w)
            if abs(y[1] - y[0]) < FLOOR: continue
            for nm, J in Js.items():
                x = np.zeros(ns); w = 0.
                for t in range(t0, H.T): z = np.zeros(O.nz); z[:ns] = x; z[-NU:] = du if t == t0 else 0; r = J[t - lo] @ z; x = r[:ns]; w += r[ns]
                e[nm].append(abs(w - (y[1] - y[0])) / max(abs(y[1] - y[0]), 1e-14))
        out += [dict(seed=seed, steps=M, change_rad=size, differences=nm, used=len(v), of=12, median_relative_error=float(np.median(v)) if v else float("nan")) for nm, v in e.items()]
    return out
def chain_small():
    """the same with a hundred times smaller change: tells nonlinearity from wrong derivatives"""
    return chain(201, 1e-9)
if __name__ == "__main__":
    for k in sys.argv[1:] or ("gap", "replay", "desat", "chain"): r = globals()[k](); r and [print(x) for x in r]
