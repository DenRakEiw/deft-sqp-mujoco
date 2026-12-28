"""Compares methods after the same number of executed physics steps, seed by seed (data/equal_sim_work.csv), and checks the speed of the servers (data/load_check_hf.csv).
Every history entry of a run is (CPU seconds, best value, physics steps executed so far). Both runs of a pair are read at N steps, N = the smaller step count of those of the two runs that used their whole CPU budget;
a run that stopped by itself keeps its last value from there on. No assumption about CPU speed enters. Position-only evaluations (contact distances, desaturation bounds, `forwards`) are not physics steps and are not counted.
Differences are method - minus in ms (negative: method is faster) or degrees (positive: method turns further).     equal_sim_work.py"""
import json, os
import numpy as np
from stats import DUCK, boot, holm, signflip, write
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"); SA = ("raw_sa", "desat_sa", "fd_ms", "spline_ps", "spline_cma")
PAIRS = {"table1": {"fd_ms": ("fd_ilqr",), "deft_then_sa": ("raw_sa", "fd_ilqr", "fd_ms_then_sa"), "fd_ms_then_sa": SA, "spline_ps": ("raw_sa", "raw_cma", "fd_ilqr"), "spline_cma": ("spline_ps", "raw_cma", "raw_sa", "fd_ilqr")},
         "table1_long": {"fd_ms": ("fd_ilqr",), "spline_ps": ("desat_sa",), "spline_cma": ("spline_ps", "desat_sa", "raw_cma", "raw_sa"), "raw_cma": ("raw_sa",), "deft_then_sa": ("raw_sa", "desat_sa", "spline_ps", "fd_ms_then_sa"), "fd_ms_then_sa": ("raw_cma", "raw_sa", "desat_sa", "spline_ps", "spline_cma", "fd_ms")},
         "table3_ppo": {"spline_ps": ("raw_sa", "raw_cma", "fd_ilqr", "fd_ilqr_speed"), "spline_cma": ("spline_ps", "raw_cma", "raw_sa")}}
for t in ("table4", "table4b"): PAIRS[t] = {"spline_ps": ("raw_sa", "raw_cma", "fd_ilqr", "fd_ms"), "spline_cma": ("spline_ps", "raw_cma", "raw_sa"), "fd_ms": ("fd_ilqr",)}
TASKS = {"table1": DUCK, "table1_long": DUCK, "table3_ppo": ("g1",), "table4": ("shadow",), "table4b": ("faive",)}
BUDGET = {"table1": 60., "table1_long": 900., "table3_ppo": 60., "table4": 45., "table4b": 45.}
def load(exp):
    R = {}
    for f in sorted(os.listdir(f"{D}/raw/{exp}")):
        if f.endswith(".json"):
            q = json.load(open(f"{D}/raw/{exp}/{f}"))
            if q.get("hist") and q.get("status", "finish") == "finish": R.setdefault((q["event"] if len(TASKS[exp]) > 1 else TASKS[exp][0], q.get("solver") or q["method"]), {})[q["seed"]] = q
    return R
def at(q, n): return [h[1] for h in q["hist"] if h[2] <= n][-1]
def compare(exp, t, m, o, A, B):
    deg = t in ("shadow", "faive"); f = -1. if deg else 5.; S = sorted(set(A) & set(B)); d, w, N, L = [], [], [], []                                          # stored values: ticks or substeps of 5 ms, or 1000 - degrees
    for s in S:
        x, y = A[s], B[s]; full = [q["sim_steps"] for q in (x, y) if q["cpu_s"] >= BUDGET[exp] - 1e-9]; n = min(full) if full else max(x["sim_steps"], y["sim_steps"]); d.append(f * (x["v"] - y["v"])); w.append(f * (at(x, n) - at(y, n))); N.append(n); L.append(x["sim_steps"] / y["sim_steps"])
    r = dict(experiment=exp, task=t, method=m, minus=o, unit="deg" if deg else "ms", seeds=len(S), million_steps=float(np.mean(N)) / 1e6, steps_ratio=float(np.median(L)))
    for k, z in (("equal_time", d), ("equal_work", w)): z = np.array(z); lo, hi = boot(z); r.update({k: float(z.mean()), k + "_lo": float(lo), k + "_hi": float(hi), k + "_better": int(np.sum(z > 1e-6 if deg else z < -1e-6)), k + "_median": float(np.median(z)), k + "_p": signflip(z)})
    return r
def speed(x, y):
    """two runs of ms_sqp on one seed: as long as values and step counts agree they do the same work; ratio of the CPU times at the last common entry"""
    k = 0
    while k < min(len(x), len(y)) and x[k][1:] == y[k][1:]: k += 1
    return (x[k - 1][0] / y[k - 1][0], x[k - 1][0]) if k > 1 else (np.nan, 0.)
def experiment(exp):
    R = load(exp); T, chk = [], []
    for t in TASKS[exp]:
        M = sorted(m for u, m in R if u == t); P = [(m, "ms_sqp") for m in M if m != "ms_sqp"] + [(m, o) for m, O in PAIRS[exp].items() for o in O]; T += [compare(exp, t, m, o, R[t, m], R[t, o]) for m, o in P]
        v = []
        for s, q in R[t, "ms_sqp"].items():
            f = f"{D}/raw/loadcheck_hf/{exp}__{t + '_' if exp.startswith('table1') else ''}{s}_ms_sqp.json"; r, c = speed(json.load(open(f))["hist"], q["hist"]); v += [r] if c > 3 else []
        v = np.array(v); chk.append(dict(experiment=exp, task=t, pairs=len(v), ratio_mean=float(v.mean()), ratio_median=float(np.median(v)), ratio_sd=float(v.std(ddof=1)), ratio_p05=float(np.percentile(v, 5)), ratio_p95=float(np.percentile(v, 95)), ratio_min=float(v.min()), ratio_max=float(v.max()))); print(chk[-1])
    for k in ("equal_time", "equal_work"):
        I = [r for r in T if r["minus"] == "ms_sqp"]                       # correction over the comparisons with ms_sqp of the experiment, the other pairs are descriptive
        for r, q in zip(I, holm([r[k + "_p"] for r in I])): r[k + "_p_holm"] = float(q)
    return T, chk
def main():
    import multiprocessing as mp
    with mp.Pool(len(TASKS)) as p: X = p.map(experiment, TASKS, chunksize=1)
    out, chk = [r for T, _ in X for r in T], [r for _, c in X for r in c]
    write(f"{D}/equal_sim_work.csv", out); write(f"{D}/load_check_hf.csv", chk)
if __name__ == "__main__": main()
