"""Statistics (sign-flip test against scipy and against full enumeration, Holm correction) and the physics-step counter of the G1 and hand simulators."""
import itertools, os, subprocess, sys
import numpy as np
ROOT = os.path.dirname(os.path.abspath(__file__)) + "/.."; sys.path[:0] = [ROOT + "/src", ROOT + "/scripts"]
import stats as T

def test_signflip():
    from scipy.stats import permutation_test
    r = np.random.default_rng(1)
    for n, m in ((30, .3), (20, .5), (15, .8), (15, 0.)):
        d = r.normal(m, 1, n); p = T.signflip(d); assert p == T.signflip(d) == T.signflip(-d); assert abs(p - permutation_test((d,), np.mean, permutation_type="samples", n_resamples=50000, rng=2).pvalue) < .012
    d = r.normal(.6, 1, 10); full = np.mean([abs(np.dot(s, d)) >= abs(d.sum()) - 1e-12 for s in itertools.product((-1, 1), repeat=10)]); assert abs(T.signflip(d) - full) < .01
    assert T.signflip(np.ones(30)) == 1 / 20001 and np.isnan(T.signflip([1.]))

def test_holm():
    assert np.allclose(T.holm([.01, .04, .03, np.nan]), [.03, .06, .06, np.nan], equal_nan=True) and np.allclose(T.holm([.5, .9]), [1., 1.]) and np.allclose(T.holm([.001] * 7), .007)
    rows = [{"p_raw": .01, "p_holm": np.nan}, {}, {"p_raw": .02, "p_holm": np.nan}, {"p_raw": float("nan"), "p_holm": np.nan}]; T.correct(rows); assert rows[0]["p_holm"] == .02 == rows[2]["p_holm"] and np.isnan(rows[3]["p_holm"])

CODE = """
import sys, os; sys.path[:0] = [sys.argv[1] + "/src", sys.argv[1] + "/scripts"]; k = sys.argv[2]
if k == "g1": import run_g1_cross_morphology as X, g1_env as E; per = lambda r: r.n * E.DEC
else: os.environ["HAND"] = k; import run_shadow_manipulation as X, shadow_env as E; per = lambda r: (E.T + E.HOLD) * E.DEC
S, P, a, _, r = X.setup(201)[-5:]; w = P.counted()[0]; x = P.roll(a); assert x.ok and P.counted()[0] - w == per(x), (P.counted()[0] - w, per(x))
for m in ("raw_cma", "spline_cma", "ms_sqp"):
    w = P.counted()[0]; o = S.SOLVERS[m](P, a, 4., 201); assert o.sim_steps == P.counted()[0] - w > 0; n = [h[2] for h in o.hist]; assert n == sorted(n) and n[0] == 0 and n[-1] <= o.sim_steps and P.roll(o.a).v == o.v <= r.v
print("ok")
"""
def robot(k): q = subprocess.run([sys.executable, "-c", CODE, ROOT, k], capture_output=True, text=True, stdin=subprocess.DEVNULL); assert q.returncode == 0 and q.stdout.strip().endswith("ok"), q.stdout[-500:] + q.stderr[-1500:]
def test_counter_g1(): robot("g1")
def test_counter_shadow(): robot("shadow")
def test_counter_faive(): robot("faive")

def test_tuned_defaults():
    """the solvers run with the settings that data/baseline_tuning.csv marks as chosen"""
    import csv, inspect, json
    from solvers import raw_search as Q, spline_ps as SP, ms_sqp as MS, fd_ilqr as FI
    F = dict(raw_cma=Q.cma, raw_sa=Q.search, spline_ps=SP.solve, spline_cma=SP.cma, ms_sqp=MS.solve_qp, fd_ms=MS.solve_fd, fd_ilqr=FI.solve); n = 0
    for r in csv.DictReader(open(ROOT + "/data/baseline_tuning.csv")):
        if r["chosen"] == "1":
            p = inspect.signature(F[r["method"]]).parameters; n += 1
            for k, v in json.loads(r["options"]).items(): assert (list(p[k].default) if isinstance(v, (list, tuple)) else p[k].default) == v, (r["method"], k)
    assert n == 7
