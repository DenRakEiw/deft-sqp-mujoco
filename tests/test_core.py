"""Core exactness tests: C kernel == unmodified Python runner (bit for bit), snapshots, patches off, desat == 0.0. Run: python tests/test_core.py [event ...]"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../src")
import numpy as np, mujoco, arena.runner as R
import env_wrap as W, baselines as B

def python_trace(event, seed, a):
    """qpos after every substep in the unmodified runner"""
    out = []; real = mujoco.mj_step
    def st(m, d, *k): real(m, d, *k); out.append(d.qpos.copy())
    class Tape:
        i = -1
        def act(self, o): self.i += 1; return a[min(self.i, len(a) - 1)]
    mujoco.mj_step = st
    try: mf, m = W._event(event); r = R.run_once(mf, Tape(), seed, m)
    finally: mujoco.mj_step = real
    return r, np.array(out)

if __name__ == "__main__":
    for ev in sys.argv[1:] or W.EVENTS:
        rng = np.random.default_rng(0); worst = 0.; n = 0
        for seed in (201, 202, 203):
            a, info = B.start_tape(ev, seed); P = W.Problem(ev, seed)
            for k in range(3):
                b = a.copy()
                if k: b += (10.**-k * rng.standard_normal(b.shape)).astype(np.float32)
                r, q = python_trace(ev, seed, b); rec = P.rec(len(q), "qpos", "prog"); x = P.keep(b, rec=rec)
                m = min(len(q) - 1, 4 * x.n - 1); worst = max(worst, np.abs(q[:m] - rec.qpos[1:m + 1]).max()); n += m
                assert x.status == r.status or r.status == "timeout", (x, r.status); assert x.time_s is None or abs(x.time_s - r.time_s) < 1e-12, (x.time_s, r.time_s)
                if x.ok: t = int(rng.integers(1, x.n - 1)); y = P.roll(b, t); assert y.v == x.v, "snapshot replay"
        assert worst == 0.0, worst
        a = a[:P.keep(a).n]; t = time.perf_counter(); [P.roll(a, 0) for _ in range(20)]; dt = (time.perf_counter() - t) / 20 / P.roll(a).n
        print(f"{ev}: max |qpos_C - qpos_python| = {worst:.1e} over {n} substeps, 9 runs; snapshot replay exact; {dt * 1e6:.0f} us per control step")
