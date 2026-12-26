"""Predicted against actual contact counts along a tape: rows of (seed, step, substep, geom1, geom2, kind, depth, angle, predicted, aligned, actual)."""
import numpy as np, mujoco
import ccd_exact as Q

def audit(P, a, substeps=None):
    m = P.m; r = P.rec(4 * len(a), "qpos", "con", "ncon"); x = P.roll(a, rec=r); d = mujoco.MjData(m); R = Q.Rules(m); out = []; dists = []
    for k in range(4 * min(x.n, len(a))) if substeps is None else substeps:
        d.qpos[:] = r.qpos[k]; mujoco.mj_kinematics(m, d); c = {}
        for g1, g2, dist, _ in r.con[k, :r.ncon[k]]: c.setdefault((int(g1), int(g2)), []).append(dist)
        for (g1, g2), w in c.items():
            if P.floor in (g1, g2):
                g = g1 + g2 - P.floor; out.append((P.seed, k // 4, k % 4, g1, g2, "plane", min(w), np.nan, R.plane_contacts(d, P.floor, g), -1, len(w)))
            elif max(g1, g2) >= P.ncourse0: continue
            else:
                o = R.pair(d, g1, g2)
                if o is None: out.append((P.seed, k // 4, k % 4, g1, g2, "mesh", min(w), np.nan, -1, -1, len(w))); continue
                out.append((P.seed, k // 4, k % 4, g1, g2, "mesh", min(w), o["angle"], 1 + o["multi"], 1 + o["aligned"], len(w)))
    return out
