"""Replays every stored G1 and hand tape from a freshly built start state and compares the score with the stored one bit for bit.   verify_robots.py table3_ppo | table4 | table4b"""
import glob, os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); sys.path.insert(0, ROOT + "/src"); os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")   # same BLAS kernel as on the benchmark servers: the dot product of the rotation score depends on it in the last bit
import numpy as np
exp = sys.argv[1]
if exp == "table4b": from faive_env import Problem
elif exp == "table4": from shadow_env import Problem
else: from g1_env import Problem
n = ok = 0; bad = []; F = sorted(glob.glob(f"{ROOT}/data/raw/{exp}/*.npz"))
for seed in sorted({os.path.basename(f)[:3] for f in F}):
    P = Problem(int(seed))
    if exp != "table3_ppo": P.reset(np.load(f"{ROOT}/data/raw/{exp}/{seed}_controller.npz")["a"][0])       # the hand starts in the pose of the first command of the start gait
    for f in (f for f in F if os.path.basename(f).startswith(seed)):
        z = np.load(f); n += 1; r = P.roll(z["a"]); good = r.v == float(z["v"]) and ("x0" not in z or np.array_equal(P.snaps[0], z["x0"])); ok += good
        if not good: bad.append((os.path.basename(f), r.status, r.v, float(z["v"])))
print(exp, n, "tapes,", ok, "exact", bad[:5]); sys.exit(bool(bad) or n == 0)
