"""Contact rules against the engine: baseline runs and randomly disturbed copies on development seeds."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../src")
import numpy as np, env_wrap as W, baselines as B, contact_audit as CA
if __name__ == "__main__":
    for ev in sys.argv[1:] or W.EVENTS:
        rng = np.random.default_rng(3); L = []
        for seed in (201, 202, 203):
            a, _ = B.start_tape(ev, seed); P = W.Problem(ev, seed); a = a[:P.roll(a).n]
            for s in (0, 1e-3, 1e-2): L += CA.audit(P, (a + s * rng.standard_normal(a.shape)).astype(np.float32))
        me = [(x[8], x[10], x[9]) for x in L if x[5] == "mesh"]; pl = [(x[8], x[10]) for x in L if x[5] == "plane"]
        one, multi = [q for q in me if q[1] == 1], [q for q in me if q[1] > 1]
        print(f"{ev}: mesh-mesh single {len(one)} wrong {sum(q[0] != 1 for q in one)} (angle only {sum(q[2] != 1 for q in one)}) | multiple {len(multi)} wrong {sum(q[0] != 2 for q in multi)} | plane-mesh {len(pl)} wrong {sum(a != b for a, b in pl)}, by count {[sum(b == k for _, b in pl) for k in (1, 2, 3)]}", flush=True)
