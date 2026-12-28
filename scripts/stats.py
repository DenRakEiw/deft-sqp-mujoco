"""Small statistics helpers: everything is paired over the evaluation seeds, intervals are seed-level bootstraps, tests are paired sign-flip permutation tests with Holm-Bonferroni correction.
stats.py    writes data/holm_primary_controls.csv (one test per task: ms_sqp against the same solver without event handling), data/hybrid_comparison.csv (fd_ms_then_sa minus deft_then_sa)"""
import csv, os, numpy as np
DRAWS = 20000
def rho(q):
    """share (%) of the accepted steps of DEFT-SQP (ms_sqp) that were computed with active event rows, i.e. hinge weight rho > 0; None for all other methods"""
    r = (q.get("info") or {}).get("rho"); return 100 * r if r is not None and (q.get("solver") or q.get("method")) == "ms_sqp" else None
def rho_summary(rows):
    v = [r["rho_positive_pct"] for r in rows if r.get("rho_positive_pct") is not None]; m, se = ms(v) if v else (float("nan"),) * 2
    return dict(rho_positive_pct=m, rho_positive_se=se, rho_positive_median=float(np.median(v)) if v else float("nan"), rho_positive_seeds=len(v))
def signflip(d, n=DRAWS):
    """two-sided paired permutation test: under the null hypothesis every paired difference may change its sign. Statistic |mean|, n random sign vectors (generator seed 0), p = (1 + hits) / (1 + n)"""
    d = np.asarray(d, float)
    if len(d) < 2: return float("nan")
    s = np.random.default_rng(0).integers(0, 2, (n, len(d))) * 2 - 1; t = abs(d.mean()); return float((1 + np.sum(np.abs(s @ d) / len(d) >= t * (1 - 1e-12) - 1e-15)) / (1 + n))
def holm(p):
    """Holm-Bonferroni adjusted p values; nan stays nan and does not count"""
    p = np.asarray(p, float); o = [i for i in np.argsort(p) if np.isfinite(p[i])]; q = np.full(len(p), np.nan); m = 0.
    for k, i in enumerate(o): m = max(m, min(1., (len(o) - k) * p[i])); q[i] = m
    return q
def paired(d, unit):
    """columns of the comparison with ms_sqp (difference = method - ms_sqp); p_holm follows in correct()"""
    return {f"minus_ms_sqp_median_{unit}": float(np.median(d)) if len(d) else float("nan"), "p_raw": signflip(d) if np.any(d) else float("nan"), "p_holm": float("nan")}
def correct(rows):
    """Holm correction over all comparisons with ms_sqp of one table"""
    I = [r for r in rows if r.get("p_raw") is not None and np.isfinite(r["p_raw"])]
    for r, q in zip(I, holm([r["p_raw"] for r in I])): r["p_holm"] = float(q)
def boot(x, f=np.mean, n=10000):
    x = np.asarray(x, float); r = np.random.default_rng(0); return tuple(np.percentile(f(x[r.integers(0, len(x), (n, len(x)))], axis=1), [2.5, 97.5])) if len(x) > 1 else (float("nan"),) * 2
def ms(x): x = np.asarray(x, float); return (float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))) if len(x) > 1 else (float(x.mean()) if len(x) else float("nan"), float("nan"))
def write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f: w = csv.DictWriter(f, keys); w.writeheader(); w.writerows({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
    print(path, len(rows), "rows")

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"); DUCK = ("sprint-2m", "roller-sprint-2m", "hill-climb-1m5", "sock-heist-6m")
TASKS = [(e, "table1", "fd_ms") for e in DUCK] + [("g1", "table3_unitree_g1", "fd_ilqr_speed"), ("shadow", "table4_shadow_hand", "fd_ms"), ("faive", "table4b_faive_hand", "fd_ms")]
def values(task, tab):
    """method -> seed -> result of the runs table; ms (smaller is better) or degrees (larger is better)"""
    V = {}
    for r in csv.DictReader(open(f"{D}/{tab}_runs.csv")):
        if r.get("event", task) == task and r.get("status", "finish") == "finish": V.setdefault(r["method"], {})[int(r["seed"])] = 1e3 * float(r["time_s"]) if "time_s" in r else float(r["rotation_deg"])
    return V
def compare(a, b, deg):
    """advantage of a over b, positive = a is better"""
    S = sorted(set(a) & set(b)); d = np.array([(a[s] - b[s]) * (1 if deg else -1) for s in S]); lo, hi = boot(d); return dict(unit="deg" if deg else "ms", seeds=len(S), advantage_mean=float(d.mean()), advantage_lo=float(lo), advantage_hi=float(hi), advantage_median=float(np.median(d)), seeds_better=int(np.sum(d > 1e-6)), seeds_worse=int(np.sum(d < -1e-6)), p_raw=signflip(d))
def primary():
    out = []
    for t, tab, c in TASKS: V = values(t, tab); out.append(dict(task=t, method="ms_sqp", control=c, **compare(V["ms_sqp"], V[c], t in ("shadow", "faive"))))
    for r, q in zip(out, holm([r["p_raw"] for r in out])): r["p_holm"] = float(q); r["significant_05"] = int(q < .05)
    write(f"{D}/holm_primary_controls.csv", out)
def hybrids():
    """positive minus_deft_then_sa_ms: the hybrid with event handling in the first phase is faster"""
    out = []
    for tab in ("table1", "table1_long"):
        for e in DUCK: V = values(e, tab); q = compare(V["deft_then_sa"], V["fd_ms_then_sa"], False); out.append(dict(table=tab, task=e, seeds=q["seeds"], **{"fd_ms_then_sa_minus_deft_then_sa" + k: q["advantage" + s] for k, s in (("_ms", "_mean"), ("_lo", "_lo"), ("_hi", "_hi"), ("_median_ms", "_median"))}, seeds_fd_slower=q["seeds_better"], seeds_fd_faster=q["seeds_worse"], p_raw=q["p_raw"]))
    for t in ("table1", "table1_long"):
        I = [r for r in out if r["table"] == t]
        for r, q in zip(I, holm([r["p_raw"] for r in I])): r["p_holm"] = float(q)
    write(f"{D}/hybrid_comparison.csv", out)
if __name__ == "__main__": primary(); hybrids()
