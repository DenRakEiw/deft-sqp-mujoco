"""Job runner for all experiments: one JSON + one tape per job under data/raw/<experiment>/, finished jobs are skipped, `data/raw/<experiment>/STOP` ends the run after the current jobs."""
import json, os, sys, time, traceback
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "1"
os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")                      # one BLAS kernel on every machine, otherwise the last bit of the hand score depends on the CPU
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); sys.path.insert(0, ROOT + "/src")
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
EVAL_SEEDS = tuple(range(101, 131)); TICK = .005

def clean(x):
    if isinstance(x, dict): return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)): return [clean(v) for v in x]
    if isinstance(x, (np.bool_, bool)): return bool(x)
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, (float, np.floating)): return float(x) if np.isfinite(x) else None
    return x
def solve_job(exp, key, event, seed, solver, budget, patch=None, start=None, **opts):
    """runs one solver on one seed (optionally in a patched simulator), checks the result with the unmodified Arena runner, stores result and tape"""
    d = f"{ROOT}/data/raw/{exp}"; f = f"{d}/{key}"
    if os.path.exists(f + ".json"): return key, "skip"
    if os.path.exists(d + "/STOP"): return key, "stopped"
    try:
        import env_wrap as W, baselines as B, desat
        from solvers import SOLVERS
        t0 = time.time(); a, info = B.start_tape(event, seed); P = W.Problem(event, seed, **(patch or {}))
        if start is not None: a = start
        r = P.roll(a); q = dict(event=event, seed=seed, solver=solver, budget_s=budget, patch=patch, opts=opts, start=info)
        if not r.ok: q.update(status="start_" + r.status)
        else:
            a = a[:r.n]; _, i = desat.desaturate(P, a); q["start_desat"] = i; o = SOLVERS[solver](P, a, budget, seed, **opts); x = P.roll(o.a); assert x.ok and x.v == o.v, (x, o.v)
            q.update(status="finish", v0=r.v, v=o.v, hist=o.hist, iters=o.iters, cpu_s=o.cpu_s, rollouts=o.rollouts, sim_steps=o.sim_steps, forwards=o.forwards, active=o.active, info={k: v for k, v in o.info.items() if k != "log"}, steps=x.n)
            if not patch: st, t = P.official(o.a); q.update(official_status=st, official_s=t); assert st == "finish" and abs(t - W.tick(o.v) * TICK) < 1e-9, (st, t, o.v)
            np.savez_compressed(f + ".npz", a=o.a, v=o.v)
        q["wall_s"] = time.time() - t0; json.dump(clean(q), open(f + ".tmp", "w")); os.replace(f + ".tmp", f + ".json"); return key, f"{q.get('v0')} -> {q.get('v')}"
    except Exception: open(f + ".err", "w").write(traceback.format_exc()); return key, "ERROR " + traceback.format_exc()[-300:]
def slot():
    """machine-wide limit over all running experiments: 8 jobs at a time, 4 between 15:00 and 16:00 (the machine is shared with other work)"""
    import fcntl
    while True:
        for i in range(4 if time.localtime().tm_hour == 15 else 8):
            f = open(f"/tmp/paper_slot_{i}", "w")
            try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); return f
            except OSError: f.close()
        time.sleep(.03 if os.environ.get("PAPER_FAST") else 1 + np.random.rand())   # PAPER_FAST=1: takes the next free slot first
def _call(j):
    f, a, k = j; s = open(os.devnull) if os.environ.get("PAPER_NOSLOT") else slot()
    try: return f(*a, **k)
    finally: s.close()
def pool(calls, workers):
    """yields the results of (function, args, kwargs) calls as they finish. multiprocessing.Pool, because ProcessPoolExecutor(max_tasks_per_child=...) deadlocks once all workers retire together (Python 3.12)."""
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=20) as p: yield from p.imap_unordered(_call, calls, chunksize=1)
def run(exp, jobs, workers):
    os.makedirs(f"{ROOT}/data/raw/{exp}", exist_ok=True); os.nice(19 - os.nice(0)); t = time.time(); bad = 0; d = f"{ROOT}/data/raw/{exp}/"; todo = [j for j in jobs if not os.path.exists(d + j["key"] + ".json")]; print(len(jobs) - len(todo), "of", len(jobs), "already finished", flush=True)
    for n, (k, m) in enumerate(pool([(solve_job, (exp,), j) for j in todo], workers)): bad += m.startswith("ERROR"); print(f"{time.time() - t:7.0f}s {n + 1}/{len(todo)} {k}: {m}", flush=True)
    print("done, errors:", bad, flush=True)
def results(exp):
    d = f"{ROOT}/data/raw/{exp}"; return {f[:-5]: json.load(open(f"{d}/{f}")) for f in sorted(os.listdir(d)) if f.endswith(".json")}
