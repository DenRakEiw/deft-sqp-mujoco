"""One tuning protocol for the sampling baselines (raw_cma, spline_cma, raw_sa and with it desat_sa, spline_ps) and the derivative-based solvers (ms_sqp, fd_ms, fd_ilqr) on the development seeds 201..204, never on evaluation seeds.
15 settings per method on the seven benchmarks (4 Microduck tasks, G1, both hands; 60 / 60 / 45 s CPU). Stage 1: the default and nine single changes. Stage 2 follows mechanically from stage 1: the four best
single changes that touch different constants, ranked 1..4, are combined as 1+2, 1+3, 2+3, 1+2+3 and 1+4. Where the best single change is the largest step size of stage 1 (edge of the tested range: both CMA-ES variants),
a three times larger step size takes the place of 1+4. For the derivative-based solvers the same rule holds for every scalar constant: where the best single change is an outer value of its range, a value three times further out takes
the place of 1+4. ms_sqp and fd_ms (on the G1 fd_ilqr_speed) get exactly the same single changes, because they share the solver. spline_ps repeats the 15 settings of its first tuning on the same machines as the others.
Score of a setting: mean over the seven benchmarks of (gain / best gain of a setting of the same method on this benchmark). One setting per method for all robots.
The runs are made by scripts/hf_run.py (phases tune1, tune2 for the sampling methods, dtune1, dtune2 for the derivative-based solvers).     tune_baselines.py table   -> data/baseline_tuning.csv (raw runs: data/raw/tuning/)"""
import itertools, sys
from common_run import *
DEV = (201, 202, 203, 204); BENCH = ("sprint-2m", "roller-sprint-2m", "hill-climb-1m5", "sock-heist-6m", "g1", "shadow", "faive"); EXP = "tuning"; W3 = [24, 48, 96]
BASE = dict(raw_cma=dict(lam=24, windows=[8, 16, 32], sigma=[-3.5, -1], stall=40), spline_cma=dict(every=4, lam=24, sigma0=.03, windows=W3, stall=20),
            raw_sa=dict(scale=[-3, -.5], temp=[-3, -.5], cool=1e-3, block=5, rounds=8, anneal=.5), spline_ps=dict(every=4, lam=16, sigma0=.03, windows=W3),
            **{m: dict(windows=W3, mu0=1e-2, R=.05, box=1., clip=.5) for m in ("ms_sqp", "fd_ms")}, fd_ilqr=dict(windows=W3, mu0=1e-2, R=.05, clip=.5))
DERIV = ("ms_sqp", "fd_ms", "fd_ilqr"); SAMPLING = tuple(m for m in BASE if m not in DERIV); SHARED = [dict(windows=[12, 24, 48]), dict(windows=[8, 16, 32]), dict(windows=[48, 96]), dict(mu0=1e-3), dict(mu0=1e-1), dict(R=.01), dict(R=.25)]
ONE = dict(raw_cma=[dict(lam=12), dict(lam=48), dict(sigma=[-2, -2]), dict(sigma=[-1.5, -1.5]), dict(sigma=[-1, -1]), dict(windows=[8]), dict(windows=[4, 8, 16]), dict(windows=W3), dict(stall=20)],
           spline_cma=[dict(every=2), dict(every=8), dict(every=16), dict(lam=12), dict(lam=48), dict(sigma0=.01), dict(sigma0=.1), dict(stall=40), dict(windows=[24])],
           raw_sa=[dict(anneal=1.), dict(anneal=0.), dict(rounds=4), dict(rounds=16), dict(block=12), dict(cool=.1), dict(scale=[-3, -1.5]), dict(scale=[-2, -.5]), dict(temp=[-1, .5])],
           spline_ps=[dict(every=2), dict(every=8), dict(lam=8), dict(lam=32), dict(sigma0=.01), dict(sigma0=.1), dict(windows=[24]), dict(windows=[96]), dict(windows=[10000])],
           **{m: [*SHARED, dict(box=.25), dict(clip=.15)] for m in ("ms_sqp", "fd_ms")}, fd_ilqr=[*SHARED, dict(clip=.15), dict(clip=1.5)])
PS2 = [dict(sigma0=.1, every=2), dict(sigma0=.1, lam=8), dict(sigma0=.1, lam=32), dict(sigma0=.1, every=2, lam=32), dict(sigma0=.3)]
def name(m, c): return "_".join([m] + [f"{k}{'-'.join(f'{x:g}' for x in (v if isinstance(v, (list, tuple)) else [v]))}" for k, v in {**BASE[m], **c}.items()])
def gain(q): return q["v0"] - q["v"] if q["event"] in ("shadow", "faive") else 100 * (1 - q["v"] / q["v0"])
def runs(m):
    """setting name -> benchmark -> seed -> gain"""
    D = {}
    for q in results(EXP).values():
        if q["status"] == "finish" and q["solver"] == m: D.setdefault(name(m, q["opts"]), {}).setdefault(q["event"], {})[q["seed"]] = gain(q)
    return D
def score(D):
    M = {n: {b: float(np.mean(list(v.values()))) for b, v in d.items() if len(v) == len(DEV)} for n, d in D.items()}; M = {n: m for n, m in M.items() if len(m) == len(BENCH)}
    best = {b: max(m[b] for m in M.values()) for b in BENCH} if M else {}; return {n: float(np.mean([m[b] / best[b] for b in BENCH])) for n, m in M.items()}, M
def further(m, a):
    """three times beyond the outer value of a scalar constant"""
    (k, v), = a.items(); return None if isinstance(v, list) else {k: float(f"{v * 3 if v > BASE[m][k] else v / 3:.3g}")}
def stage(m, k):
    if k == 1: return [{}, *ONE[m]]
    if m == "spline_ps": return PS2
    s, _ = score({n: d for n, d in runs(m).items() if n in {name(m, c) for c in stage(m, 1)}}); assert len(s) == 10, (m, len(s)); r = []
    for c in sorted(ONE[m], key=lambda c: -s[name(m, c)]):
        if not any(set(c) & set(x) for x in r): r.append(c)
    a, b, c, d = r[:4]
    if m in DERIV: return [{**a, **b}, {**a, **c}, {**b, **c}, {**a, **b, **c}, further(m, a) or {**a, **d}]
    wide = {"raw_cma": (dict(sigma=[-1, -1]), dict(sigma=[-.5, -.5])), "spline_cma": (dict(sigma0=.1), dict(sigma0=.3))}.get(m); return [{**a, **b}, {**a, **c}, {**b, **c}, {**a, **b, **c}, wide[1] if wide and a == wide[0] else {**a, **d}]
def one(m, bench, seed, c):
    c = {**BASE[m], **c}; d = f"{ROOT}/data/raw/{EXP}"; os.makedirs(d, exist_ok=True); key = f"{bench}_{seed}_{name(m, c)}"; f = f"{d}/{key}.json"
    if os.path.exists(f): return key, "skip"
    if bench in BENCH[:4]: return solve_job(EXP, key, bench, seed, m, 60., **c)
    try:
        if bench == "g1": import run_g1_cross_morphology as X; bud = 60.
        else: os.environ["HAND"] = bench; import run_shadow_manipulation as X; bud = 45.
        S, P, a, _, r = X.setup(seed)[-5:]; o = S.SOLVERS["fd_ilqr_speed" if (m, bench) == ("fd_ms", "g1") else m](P, a, bud, seed, **c); x = P.roll(o.a); assert x.ok and x.v == o.v
        json.dump(clean(dict(event=bench, seed=seed, solver=m, opts=c, status="finish", budget_s=bud, v0=r.v, v=o.v, iters=o.iters, cpu_s=o.cpu_s, rollouts=o.rollouts, sim_steps=o.sim_steps, hist=o.hist, info=o.info)), open(f + ".tmp", "w")); os.replace(f + ".tmp", f); return key, f"{r.v:.2f} -> {o.v:.2f}"
    except Exception: return key, "ERROR " + traceback.format_exc()[-500:]
def table():
    from stats import write
    out = []
    for m in BASE:
        s, M = score(runs(m)); O = {name(m, q["opts"]): q["opts"] for q in results(EXP).values() if q["solver"] == m}; top = max(s, key=s.get) if s else None; first = {name(m, c) for c in stage(m, 1)}
        for n in sorted(s, key=s.get, reverse=True): out.append(dict(method=m, setting=n[len(m) + 1:], stage=1 if n in first else 2, seeds=len(DEV), score=s[n], default=int(n == name(m, {})), chosen=int(n == top), **M[n], options=json.dumps(O[n]))); print(f"{m:11s} {n[len(m) + 1:]:64s} {s[n]:.3f}", *(f"{M[n][b]:7.2f}" for b in BENCH))
    write(f"{ROOT}/data/baseline_tuning.csv", out)
if __name__ == "__main__" and sys.argv[1:] == ["table"]: table()
