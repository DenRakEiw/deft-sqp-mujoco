"""Quick look at one solver on one development seed: try_solver.py <event> <seed> <solver> <CPU seconds>"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../src")
import numpy as np, env_wrap as W, baselines as B
from solvers import SOLVERS
if __name__ == "__main__":
    ev, sd, m, bud = sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4]); a, _ = B.start_tape(ev, sd); P = W.Problem(ev, sd); o = SOLVERS[m](P, a, bud, sd); st, t = P.official(o.a)
    h = [next((v for c, v in reversed(o.hist) if c <= x)) for x in (0, bud / 8, bud / 4, bud / 2, bud)]; print(f"{ev} {sd} {m:15s} ticks {np.round(h, 2)} official {st} {t} iters {o.iters} rollouts {o.rollouts:.0f} active {o.active:.2f} cpu {o.cpu_s:.0f}", {k: v for k, v in o.info.items() if k != 'log'}, flush=True)
    if os.environ.get("V"): [print("   ", x) for x in o.info.get("log", [])]
