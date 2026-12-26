"""Desaturation must not change one bit of the run: assert diff == 0.0 over all substep states, torques and voltages."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../src")
import numpy as np, env_wrap as W, baselines as B, desat as D
if __name__ == "__main__":
    for ev in sys.argv[1:] or W.EVENTS:
        o = []
        for seed in range(201, 206):
            a, _ = B.start_tape(ev, seed); P = W.Problem(ev, seed); r = P.roll(a); a = a[:r.n]; b = D.clamp(P, a); diff = D.difference(P, a, b)
            assert diff == 0.0, (ev, seed, diff)
            _, i = D.desaturate(P, a); e = np.float32(1e-4); hit = []  # one-sided derivative at the edge: a value moved to a limit reacts to a step towards the inside
            T, J = np.where((np.abs(b - a) > 1e-3)); rng = np.random.default_rng(seed); k = rng.permutation(len(T))[:60]
            for t, j in zip(T[k], J[k]):
                if t >= r.n - 2: continue
                for s, x in ((a, "raw"), (b, "desat")):
                    c = s.copy(); c[t, j] -= e * np.sign(a[t, j] - b[t, j]); q = P.rec(4 * r.n, "qpos"); P.roll(c, rec=q); q0 = P.rec(4 * r.n, "qpos"); P.roll(s, rec=q0); hit.append((x, np.abs(q.qpos - q0.qpos).max() > 0))
            f = lambda x: np.mean([h for y, h in hit if y == x]); o.append((i["dead"], i["clipped_updates"], i["max_abs_before"], i["max_abs_after"], f("raw"), f("desat")))
        print(ev, "diff == 0.0 on 5 seeds | dead values %.3f, clipped updates %.3f, max|a| %.1f -> %.1f, moved values that react to an inward step of 1e-4 rad: raw %.2f, desaturated %.2f" % tuple(np.mean(o, 0)))
