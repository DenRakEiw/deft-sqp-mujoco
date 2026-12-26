"""data/*.csv -> paper/generated_numbers.tex (one \\newcommand per number) and paper/generated_numbers_audit.csv (macro, printed value, raw value, source).

Every empirical number of the paper is printed through one of these macros; nothing is typed by hand in main.tex. The script only reads data/*.csv (never data/raw/).
Statistics computed here use scripts/stats.py (the same paired seed-level bootstrap, 10,000 draws, generator seed 0, as the Phase-1 tables).
Macro names contain letters only: <table prefix><task or system><method or condition><quantity>.

    python scripts/export_latex_macros.py            # write both files
    python scripts/export_latex_macros.py --check    # exit 1 if the files on disk differ from a fresh export
"""
import csv, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats import boot, ms

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
D = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "paper", "generated_numbers.tex")
AUDIT = os.path.join(ROOT, "paper", "generated_numbers_audit.csv")

EV = {"sprint-2m": "Sprint", "roller-sprint-2m": "Roller", "hill-climb-1m5": "Hill", "sock-heist-6m": "Heist"}
ME = {"ppo_network": "Ppo", "start_tape": "Start", "controller": "Ctrl", "raw_cma": "Cma", "raw_sa": "Sa", "desat_sa": "DesatSa", "fd_ilqr": "Ilqr", "fd_ilqr_speed": "IlqrSpeed", "fd_ms": "FdMs", "desat_ilqr": "DesatIlqr",
      "event_lp_naive": "LpNaive", "event_lp_exact": "LpExact", "ms_slp": "Slp", "ilqr_then_lp": "Hybrid", "ms_sqp": "Deft"}
ART = {"com_finish": "Com", "upright": "Upright", "self_limit": "Self", "cylinder": "Cyl", "ramp": "Ramp"}
TAPE = {"ppo": "Start", "fd_ilqr": "Ilqr", "bk1e-09": "BkNano", "bk1e-05": "BkTenMicro", "bk1e-04": "BkTenthMm", "bk5e-04": "BkHalfMm", "bk2e-03": "BkTwoMm"}
LEVEL = {1e-6: "NoiseA", 1e-5: "NoiseB", 1e-4: "NoiseC", 1e-3: "NoiseD", 1e-2: "NoiseE"}
CTRL = {"open": "Open", "tvlqr": "Lqr", "network": "Net"}
STEP = {5.0: "Five", 2.5: "TwoFive", 1.0: "One", 0.5: "Half", 0.25: "Quarter"}
SYS = {"Microduck, 4 tasks": "Duck", "Unitree G1": "Gi", "MuJoCo humanoid": "Hum"}
CPU = {1.0: "One", 2.0: "Two", 5.0: "Five", 10.0: "Ten", 20.0: "Twenty", 30.0: "Thirty", 45.0: "FortyFive", 60.0: "Sixty"}
NSTEP = {4: "Four", 8: "Eight", 12: "Twelve", 16: "Sixteen", 24: "TwentyFour", 48: "FortyEight"}

M = {}                                     # name -> (printed, raw, source)

def R(name):
    with open(os.path.join(D, name + ".csv"), newline="") as f: return list(csv.DictReader(f))

def minus(s): return "\\ensuremath{-}" + s[1:] if s.startswith("-") else s

def fx(x, d):
    """fixed number of decimals; a rounded zero never carries a sign"""
    if x is None or not np.isfinite(x): return "n/a"
    s = f"{x:.{d}f}"
    if float(s) == 0: s = s.lstrip("-")
    return minus(s)

def it(x):
    """integer with a thin group separator"""
    return minus(f"{int(round(x)):,}".replace(",", "{,}"))

def sci(x, d=1):
    """mantissa x 10^exponent"""
    if x is None or not np.isfinite(x): return "n/a"
    if x == 0: return "0"
    m, e = f"{x:.{d}e}".split("e"); return "\\ensuremath{" + m + "\\times 10^{" + str(int(e)) + "}}"

def sig(x, n=2):
    """n significant digits, plain notation"""
    if x is None or not np.isfinite(x): return "n/a"
    if x == 0: return "0"
    if abs(x) >= 1e4: return sci(x, n - 1)
    e = int(np.floor(np.log10(abs(x)))); x = round(x, n - 1 - e); return fx(x, max(0, n - 1 - e))

def put(name, printed, raw, src):
    assert re.fullmatch(r"[A-Za-z]+", name), name
    assert name not in M, "duplicate macro " + name
    M[name] = (printed, raw, src)

def F(x):
    try: return float(x)
    except (TypeError, ValueError): return float("nan")

# ---------------------------------------------------------------------------------------------------------------- Table 1: main benchmark (Microduck)
def table1():
    src = "table1_benchmark.csv"; T = R("table1_benchmark")
    put("BmSeeds", it(F(T[0]["runs"])), T[0]["runs"], src)
    for r in T:
        p = "Bm" + EV[r["event"]] + ME[r["method"]]; s = f"{src}[{r['event']},{r['method']}]"
        put(p + "Time", fx(F(r["time_s"]), 3), r["time_s"], s); put(p + "TimeSe", fx(1e3 * F(r["time_se"]), 1), r["time_se"], s + " (x1000: ms)")
        put(p + "Succ", fx(100 * F(r["success_rate"]), 0), r["success_rate"], s)
        if r["method"] in ("ppo_network", "start_tape"): continue
        for k, q, d in (("Gain", "gain_start_pct", 2), ("GainSe", "gain_start_se", 2), ("GainLo", "gain_start_lo", 2), ("GainHi", "gain_start_hi", 2), ("GainPpo", "gain_ppo_pct", 2),
                        ("Diff", "minus_ms_sqp_ms", 1), ("DiffLo", "minus_ms_sqp_lo", 1), ("DiffHi", "minus_ms_sqp_hi", 1), ("Active", "active_columns_pct", 0), ("SecIter", "s_per_iteration", 1), ("Iter", "iterations", 1)):
            put(p + k, fx(F(r[q]), d), r[q], s)
        put(p + "Roll", it(F(r["rollouts"])), r["rollouts"], s); put(p + "Slower", it(F(r["seeds_slower_than_ms_sqp"])), r["seeds_slower_than_ms_sqp"], s); put(p + "Faster", it(F(r["seeds_faster_than_ms_sqp"])), r["seeds_faster_than_ms_sqp"], s)
        put(p + "SeedsPpo", it(F(r["seeds_ppo"])), r["seeds_ppo"], s)
    U = R("table1_runs"); c = [F(x["cpu_s"]) for x in U if x["cpu_s"] not in ("", "nan")]
    put("BmCpu", fx(np.median(c), 0), repr(float(np.median(c))), "table1_runs.csv median cpu_s"); put("BmCpuMax", fx(max(c), 1), repr(max(c)), "table1_runs.csv max cpu_s"); put("BmRuns", it(len(c)), len(c), "table1_runs.csv rows with a solver")
    put("BmFallbacks", it(sum(F(x["fallbacks"]) for x in U if x["fallbacks"] not in ("", "nan"))), "sum", "table1_runs.csv sum fallbacks")
    put("BmDesatDiffMax", fx(max(F(x["desat_difference"]) for x in U if x["desat_difference"] not in ("", "nan")), 1), "max", "table1_runs.csv max desat_difference")
    A = R("table1_anytime")
    for r in A:
        if r["method"] in ("fd_ilqr", "ms_sqp", "raw_sa", "raw_cma") and F(r["cpu_s"]) in (10.0, 30.0, 60.0):
            put("At" + EV[r["event"]] + ME[r["method"]] + CPU[F(r["cpu_s"])], fx(F(r["gain_start_pct"]), 2), r["gain_start_pct"], f"table1_anytime.csv[{r['event']},{r['method']},{r['cpu_s']}]")

# ---------------------------------------------------------------------------------------------------------------- Table 2: benchmark rules
def table2():
    src = "table2_loopholes.csv"
    for r in R("table2_loopholes"):
        p = "Lh" + EV[r["event"]] + ART[r["artefact"]]; s = f"{src}[{r['event']},{r['artefact']}]"
        for k, q, d in (("Cost", "cost_ms", 1), ("CostSe", "cost_se", 1), ("CostLo", "cost_lo", 1), ("CostHi", "cost_hi", 1), ("Unpatched", "unpatched_s", 3), ("Patched", "patched_s", 3), ("GainUn", "gain_unpatched_pct", 2), ("GainPa", "gain_patched_pct", 2)):
            put(p + k, fx(F(r[q]), d), r[q], s)
        put(p + "Survives", fx(100 * F(r["unpatched_tape_survives"]), 0), r["unpatched_tape_survives"], s); put(p + "NetSurvives", fx(100 * F(r["network_survives"]), 0), r["network_survives"], s)
        put(p + "Seeds", it(F(r["seeds"])), r["seeds"], s)

# ---------------------------------------------------------------------------------------------------------------- Table 3: Unitree G1
def table3():
    src = "table3_unitree_g1.csv"; T = R("table3_unitree_g1"); put("GiSeeds", it(F(T[0]["seeds"])), T[0]["seeds"], src)
    for r in T:
        p = "Gi" + ME[r["method"]]; s = f"{src}[{r['method']}]"
        for k, q, d in (("Time", "time_s", 3), ("Gain", "gain_start_pct", 1), ("GainSe", "gain_start_se", 1), ("GainLo", "gain_start_lo", 1), ("GainHi", "gain_start_hi", 1), ("Diff", "minus_ms_sqp_ms", 1), ("DiffLo", "minus_ms_sqp_lo", 1), ("DiffHi", "minus_ms_sqp_hi", 1),
                        ("Iter", "iterations", 1), ("Active", "active_columns_pct", 1), ("Sat", "saturated_pct", 2), ("Pelvis", "pelvis_minus_com_mm", 0), ("PelvisSe", "pelvis_minus_com_se", 0), ("PeakSpeed", "peak_pelvis_speed_m_s", 1),
                        ("JointRatio", "peak_joint_speed_ratio", 3), ("Pen", "deepest_penetration_mm", 0)):
            put(p + k, fx(F(r[q]), d), r[q], s)
        put(p + "TimeSe", fx(1e3 * F(r["time_se"]), 1), r["time_se"], s + " (x1000: ms)"); put(p + "Succ", fx(100 * F(r["success_rate"]), 0), r["success_rate"], s)
        if np.isfinite(F(r["rollouts"])): put(p + "Roll", it(F(r["rollouts"])), r["rollouts"], s)
    for r in R("table3_unitree_g1_anytime"):
        if F(r["cpu_s"]) in (5.0, 10.0, 20.0, 60.0) and r["method"] in ("fd_ilqr", "fd_ilqr_speed", "ms_sqp"): put("AtGi" + ME[r["method"]] + CPU[F(r["cpu_s"])], fx(F(r["gain_start_pct"]), 1), r["gain_start_pct"], f"table3_unitree_g1_anytime.csv[{r['method']},{r['cpu_s']}]")
    U = R("table3_unitree_g1_runs"); c = [F(x["cpu_s"]) for x in U if x["cpu_s"] not in ("", "nan")]; put("GiCpu", fx(np.median(c), 0), repr(float(np.median(c))), "table3_unitree_g1_runs.csv median cpu_s")
    put("GiFallbacks", it(sum(F(x["fallbacks"]) for x in U if x["fallbacks"] not in ("", "nan"))), "sum", "table3_unitree_g1_runs.csv sum fallbacks")
    put("GiDesatDiffMax", fx(max(F(x["desat_difference"]) for x in U if x["desat_difference"] not in ("", "nan")), 1), "max", "table3_unitree_g1_runs.csv max desat_difference")
    # control for the joint-speed rule: paired differences computed from the run file (same bootstrap as the tables)
    tm = {}
    for x in U:
        if x["time_s"] not in ("", "nan"): tm.setdefault(x["method"], {})[int(F(x["seed"]))] = F(x["time_s"])
    if "fd_ilqr_speed" in tm:
        sd = sorted(tm["ms_sqp"]); assert sd == sorted(tm["fd_ilqr"]) == sorted(tm["fd_ilqr_speed"]); z = "table3_unitree_g1_runs.csv paired over seeds, bootstrap: "
        d = [1e3 * (tm["fd_ilqr"][i] - tm["fd_ilqr_speed"][i]) for i in sd]; lo, hi = boot(d); m = ms(d)[0]
        put("GiIlqrMinusSpeed", fx(m, 1), repr(float(m)), z + "fd_ilqr - fd_ilqr_speed, ms"); put("GiIlqrMinusSpeedLo", fx(lo, 1), repr(float(lo)), z + "fd_ilqr - fd_ilqr_speed, ms"); put("GiIlqrMinusSpeedHi", fx(hi, 1), repr(float(hi)), z + "fd_ilqr - fd_ilqr_speed, ms")
        put("GiIlqrMinusSpeedSeeds", it(sum(x > 0 for x in d)), "count", z + "seeds on which fd_ilqr_speed is faster than fd_ilqr")
        e = [1e3 * (tm["fd_ilqr"][i] - tm["ms_sqp"][i]) for i in sd]; sh = 100 * np.mean(d) / np.mean(e)
        put("GiSpeedShare", fx(sh, 0), repr(float(sh)), z + "100 * mean(fd_ilqr - fd_ilqr_speed) / mean(fd_ilqr - ms_sqp)")
        f = [tm["fd_ilqr_speed"][i] - tm["ms_sqp"][i] for i in sd]
        put("GiIlqrSpeedFaster", it(sum(x < 0 for x in f)), "count", z + "seeds on which fd_ilqr_speed is faster than ms_sqp"); put("GiIlqrSpeedSlower", it(sum(x > 0 for x in f)), "count", z + "seeds on which fd_ilqr_speed is slower than ms_sqp")
    put("GiStartNoise", it(sum(F(x["start_noise"]) > 0 for x in U if x["method"] == "controller")), "count", "table3_unitree_g1_runs.csv controller rows with start_noise > 0")

# ---------------------------------------------------------------------------------------------------------------- Tables 4, 4b: hands
def hand(tab, pre):
    src = tab + ".csv"; T = R(tab); put(pre + "Seeds", it(F(T[0]["seeds"])), T[0]["seeds"], src)
    for r in T:
        p = pre + ME[r["method"]]; s = f"{src}[{r['method']}]"
        for k, q, d in (("Rot", "rotation_deg", 0), ("RotSe", "rotation_se", 0), ("Gain", "gain_deg", 0), ("GainSe", "gain_se", 0), ("GainLo", "gain_lo", 0), ("GainHi", "gain_hi", 0), ("Diff", "minus_ms_sqp_deg", 0), ("DiffLo", "minus_ms_sqp_lo", 0),
                        ("DiffHi", "minus_ms_sqp_hi", 0), ("Better", "seeds_better_than_ms_sqp", 0), ("Iter", "iterations", 1), ("Active", "active_columns_pct", 1), ("CtrlSat", "ctrl_saturated_pct", 1), ("ForceSat", "force_saturated_pct", 2),
                        ("Pen", "deepest_penetration_mm", 1), ("Succ", "success_rate", 0)):
            v = F(r[q]) * (100 if q == "success_rate" else 1); put(p + k, fx(v, d), r[q], s)
        if np.isfinite(F(r["rollouts"])): put(p + "Roll", it(F(r["rollouts"])), r["rollouts"], s)
    U = R(tab + "_runs"); c = [F(x["cpu_s"]) for x in U if x["cpu_s"] not in ("", "nan")]; put(pre + "Cpu", fx(np.median(c), 0), repr(float(np.median(c))), tab + "_runs.csv median cpu_s")
    put(pre + "Fallbacks", it(sum(F(x["fallbacks"]) for x in U if x["fallbacks"] not in ("", "nan"))), "sum", tab + "_runs.csv sum fallbacks")
    put(pre + "DesatDiffMax", fx(max(F(x["desat_difference"]) for x in U if x["desat_difference"] not in ("", "nan")), 1), "max", tab + "_runs.csv max desat_difference")
    # control for the solver structure (fd_ms): paired differences from the run file, same bootstrap as the tables
    ro = {}
    for x in U:
        if x["rotation_deg"] not in ("", "nan"): ro.setdefault(x["method"], {})[int(F(x["seed"]))] = F(x["rotation_deg"])
    if "fd_ms" in ro:
        sd = sorted(ro["ms_sqp"]); assert sd == sorted(ro["fd_ilqr"]) == sorted(ro["fd_ms"]); z = tab + "_runs.csv paired over seeds, bootstrap: "
        d = [ro["fd_ms"][i] - ro["fd_ilqr"][i] for i in sd]; lo, hi = boot(d); m = ms(d)[0]
        for k, v in (("", m), ("Lo", lo), ("Hi", hi)): put(pre + "FdMsMinusIlqr" + k, fx(v, 0), repr(float(v)), z + "fd_ms - fd_ilqr, deg")
        put(pre + "FdMsMinusIlqrSeeds", it(sum(x > 0 for x in d)), "count", z + "seeds on which fd_ms turns further than fd_ilqr")
        e = [ro["ms_sqp"][i] - ro["fd_ilqr"][i] for i in sd]; put(pre + "DeftMinusIlqr", fx(np.mean(e), 0), repr(float(np.mean(e))), z + "mean(ms_sqp - fd_ilqr), deg")
        f = [ro["ms_sqp"][i] - ro["fd_ms"][i] for i in sd]; put(pre + "DeftMinusFdMs", fx(np.mean(f), 0), repr(float(np.mean(f))), z + "mean(ms_sqp - fd_ms), deg")
        put(pre + "DeftMinusFdMsMedian", fx(np.median(f), 0), repr(float(np.median(f))), z + "median(ms_sqp - fd_ms), deg")
        sh = 100 * np.mean(d) / np.mean(e); put(pre + "SolverShare", fx(sh, 0), repr(float(sh)), z + "100 * mean(fd_ms - fd_ilqr) / mean(ms_sqp - fd_ilqr)")
    for r in R(tab + "_anytime"):
        if F(r["cpu_s"]) == 30.0 and r["method"] in ("fd_ms", "ms_sqp", "fd_ilqr"): put(pre + "At" + ME[r["method"]] + "Thirty", fx(F(r["gain_deg"]), 0), r["gain_deg"], f"{tab}_anytime.csv[{r['method']},30]")

# ---------------------------------------------------------------------------------------------------------------- contact-count rules
def confusion():
    src = "contact_confusion.csv"; T = R("contact_confusion"); K = {"mesh": "Mesh", "plane": "Plane"}; C = {"one": "One", "two or more": "Multi"}; tot = wrong = 0
    for r in T:
        e = "All" if r["event"] == "all" else EV[r["event"]]; p = "Cf" + e + K[r["pair_kind"]] + C[r["true_class"]]; s = f"{src}[{r['event']},{r['pair_kind']},{r['true_class']}]"
        put(p + "Cases", it(F(r["cases"])), r["cases"], s); put(p + "Correct", it(F(r["correct"])), r["correct"], s)
        if r["event"] == "all":
            tot += int(r["cases"]); wrong += int(r["cases"]) - int(r["correct"]); put(p + "Recall", fx(100 * F(r["recall"]), 1), r["recall"], s); put(p + "Exact", it(F(r["exact_count_correct"])), r["exact_count_correct"], s); put(p + "ThreePlus", it(F(r["three_or_more"])), r["three_or_more"], s)
    g = {(r["pair_kind"], r["true_class"]): int(r["cases"]) for r in T if r["event"] == "all"}
    put("CfTotal", it(tot), tot, src + " sum of cases, event=all"); put("CfWrong", it(wrong), wrong, src + " sum of cases-correct, event=all")
    for k, n in K.items():
        a, b = g[k, "one"], g[k, "two or more"]; put("Cf" + n + "Total", it(a + b), a + b, src); put("Cf" + n + "MultiShare", fx(100 * b / (a + b), 1), b / (a + b), src + " multi/(one+multi)")
    put("CfMujoco", T[0]["mujoco"], T[0]["mujoco"], src + " column mujoco")

# ---------------------------------------------------------------------------------------------------------------- Figure 1 and the cross-domain anatomy
def quart(pre, x, src, d=1, unit=""):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    for k, v in (("Median", np.median(x)), ("QLo", np.percentile(x, 25)), ("QHi", np.percentile(x, 75)), ("Max", x.max())): put(pre + k, sig(v, 2) if d is None else fx(v, d), repr(float(v)), src)

def anatomy():
    ev = R("fig1_a_cliff_events"); src = "fig1_a_cliff_events.csv"; J = [abs(F(x["jump_mm"])) for x in ev]
    put("AnDuckOnsets", it(len(ev)), len(ev), src + " rows"); put("AnDuckRuns", it(len({(x["event"], x["seed"]) for x in ev})), "distinct (event, seed)", src)
    quart("AnDuckJump", J, src + " |jump_mm|", None); c = np.median([abs(F(x["control_2nm_mm"])) for x in ev]); put("AnDuckControlMedian", sci(c), repr(float(c)), src + " median |control_2nm_mm|")
    put("AnDuckOverOneMm", fx(100 * np.mean(np.array(J) > 1), 0), "share", src + " share of |jump_mm| > 1")
    for e, n in EV.items(): put("AnDuckOnsets" + n, it(sum(x["event"] == e for x in ev)), "count", src)
    f = [F(x["onset_force_N"]) for x in ev]; put("AnDuckForceMedian", fx(np.median(f), 0), repr(float(np.median(f))), src + " median onset_force_N")
    q = R("fig1_c_clipping"); src = "fig1_c_clipping.csv"; put("DsDuckRuns", it(sum(x["tape"] == "raw" for x in q)), "rows tape=raw", src)
    for e, n in EV.items():
        raw = [x for x in q if x["event"] == e and x["tape"] == "raw"]; des = [x for x in q if x["event"] == e and x["tape"] == "desaturated"]
        put("Ds" + n + "DeadRaw", fx(100 * np.mean([F(x["share_dead_measured"]) for x in raw]), 0), "mean", src + f"[{e},raw] share_dead_measured"); put("Ds" + n + "DeadDesat", fx(100 * np.mean([F(x["share_dead_measured"]) for x in des]), 0), "mean", src + f"[{e},desaturated] share_dead_measured")
        put("Ds" + n + "DeadRing", fx(100 * np.mean([F(x["share_dead_ring"]) for x in raw]), 0), "mean", src + f"[{e},raw] share_dead_ring"); put("Ds" + n + "Clipped", fx(100 * np.mean([F(x["share_clipped_updates"]) for x in des]), 0), "mean", src + f"[{e},desaturated] share_clipped_updates")
        put("Ds" + n + "MaxRaw", fx(max(F(x["max_abs_action"]) for x in raw), 1), "max", src + f"[{e},raw] max_abs_action"); put("Ds" + n + "MaxDesat", fx(max(F(x["max_abs_action"]) for x in des), 1), "max", src + f"[{e},desaturated] max_abs_action")
    put("DsDuckDiffMax", fx(max(F(x["state_difference"]) for x in q), 1), "max", src + " max state_difference"); put("DsDuckFallbacks", it(sum(int(x["fallback"]) for x in q)), "sum", src + " sum fallback")
    put("DsDuckTested", it(sum(int(x["tested"]) for x in q if x["tape"] == "raw")), "sum", src + " sum tested, raw")
    q = R("fig1_d_facets"); src = "fig1_d_facets.csv"; y = {w: np.array([F(x["spin_change_rad_s"]) for x in q if x["wheel"] == w]) for w in ("mesh", "cylinder")}
    put("FcMeshMin", fx(y["mesh"].min(), 2), repr(float(y["mesh"].min())), src); put("FcMeshMax", fx(y["mesh"].max(), 2), repr(float(y["mesh"].max())), src); put("FcMeshStep", fx(np.abs(np.diff(y["mesh"])).max(), 2), "max |difference of neighbours|", src)
    put("FcCyl", fx(y["cylinder"].mean(), 2), repr(float(y["cylinder"].mean())), src); put("FcCylSpread", sci(np.ptp(y["cylinder"])), repr(float(np.ptp(y["cylinder"]))), src + " max-min, cylinder"); put("FcSamples", it(len(y["mesh"])), len(y["mesh"]), src)
    # G1
    ev = R("g1_anatomy_cliff"); src = "g1_anatomy_cliff.csv"; J = [abs(F(x["jump_mm"])) for x in ev]; put("AnGiOnsets", it(len(ev)), len(ev), src); put("AnGiSeeds", it(len({x["seed"] for x in ev})), "distinct seeds", src)
    quart("AnGiJump", J, src + " |jump_mm|", None); c = np.median([abs(F(x["control_2nm_mm"])) for x in ev]); put("AnGiControlMedian", sci(c), repr(float(c)), src + " median |control_2nm_mm|")
    q = R("g1_saturation"); src = "g1_saturation.csv"
    for t, n in (("raw", "Raw"), ("desaturated", "Desat")):
        y = [x for x in q if x["tape"] == t]; put("DsGiDead" + n, fx(100 * np.mean([F(x["dead_columns"]) for x in y]), 2), "mean", src + f"[{t}] dead_columns"); put("DsGiSat" + n, fx(100 * np.mean([F(x["saturated_substeps"]) for x in y]), 2), "mean", src + f"[{t}] saturated_substeps")
    put("DsGiDiffMax", fx(max(F(x["state_difference"]) for x in q), 1), "max", src + " max state_difference"); put("DsGiFallbacks", it(sum(int(x["fallback"]) for x in q)), "sum", src)
    q = R("g1_torque_limit_jump"); src = "g1_torque_limit_jump.csv"
    for i, n in (("implicitfast", "Fast"), ("implicit", "Impl"), ("Euler", "Euler")):
        for h, hn in (("0.005", "Five"), ("0.0005", "Half")):
            v = sorted((F(x["torque_minus_limit_Nm"]), F(x["knee_velocity_rad_s"])) for x in q if x["integrator"] == i and x["timestep_s"] == h); lo = max(x for x in v if x[0] < 0); hi = min(x for x in v if x[0] > 0)
            put("Tl" + n + hn + "Below", fx(lo[1], 2), repr(lo), src + f"[{i},{h}] largest negative offset"); put("Tl" + n + hn + "Above", fx(hi[1], 2), repr(hi), src + f"[{i},{h}] smallest positive offset"); put("Tl" + n + hn + "Jump", fx(hi[1] - lo[1], 2), repr(hi[1] - lo[1]), src + f"[{i},{h}] above-below")
    # hands
    for tag, pre in (("shadow", "Sh"), ("faive", "Fa")):
        a = R(tag + "_onsets"); src = tag + "_onsets.csv"; ev = [x for x in a if x["both_valid"] == "1"]; put("An" + pre + "OnsetsAll", it(len(a)), len(a), src); put("An" + pre + "Onsets", it(len(ev)), len(ev), src + " both_valid=1"); put("An" + pre + "Seeds", it(len({x["seed"] for x in ev})), "distinct seeds", src)
        quart("An" + pre + "Jump", [abs(F(x["jump_position_mm"])) for x in ev], src + " |jump_position_mm|", None); quart("An" + pre + "Control", [abs(F(x["control_2nm_position_mm"])) for x in ev], src + " |control_2nm_position_mm|", None)
        w = np.median([abs(F(x["jump_turn_rate_deg_s"])) for x in ev]); put("An" + pre + "TurnMedian", fx(w, 0), repr(float(w)), src + " median |jump_turn_rate_deg_s|")
        j, c = np.median([abs(F(x["jump_position_mm"])) for x in ev]), np.median([abs(F(x["control_2nm_position_mm"])) for x in ev]); put("An" + pre + "Ratio", fx(j / c, 0), repr(float(j / c)), src + " median jump / median control")
        q = R(tag + "_saturation"); src = tag + "_saturation.csv"
        for t, n in (("raw", "Raw"), ("desaturated", "Desat")):
            y = [x for x in q if x["tape"] == t]
            for k, col in (("Dead", "dead_columns"), ("Ctrl", "beyond_ctrlrange"), ("Force", "at_forcerange"), ("Limited", "limited")): put("Ds" + pre + k + n, fx(100 * np.mean([F(x[col]) for x in y]), 1), "mean", src + f"[{t}] {col}")
        put("Ds" + pre + "DiffMax", fx(max(F(x["max_qpos_difference"]) for x in q), 1), "max", src + " max max_qpos_difference"); put("Ds" + pre + "Fallbacks", it(sum(int(x["fallback"]) for x in q)), "sum", src)

# ---------------------------------------------------------------------------------------------------------------- chained one-step Jacobians
def chain():
    c = R("chain_error"); src = "chain_error.csv"; put("ChDuckSeeds", it(len({x["seed"] for x in c})), "distinct seeds", src)
    for e, n in EV.items():
        for st in (12, 24, 48):
            y = [x for x in c if x["event"] == e and int(x["steps"]) == st]; p = "Ch" + n + NSTEP[st]
            put(p + "Event", fx(100 * np.nanmedian([F(x["rel_error_event"]) for x in y]), 0), "median", src + f"[{e},{st}] rel_error_event"); put(p + "Central", fx(100 * np.nanmedian([F(x["rel_error_central"]) for x in y]), 0), "median", src + f"[{e},{st}] rel_error_central")
            put(p + "Kept", fx(100 * np.mean([F(x["pattern_kept"]) for x in y]), 1), "mean", src + f"[{e},{st}] pattern_kept")
    for tag, pre in (("g1", "Gi"), ("shadow", "Sh"), ("faive", "Fa")):
        c = R(tag + "_chain_error"); src = tag + "_chain_error.csv"; put("Ch" + pre + "Seeds", it(len({x["seed"] for x in c})), "distinct seeds", src)
        for st in sorted({int(x["steps"]) for x in c}):
            for d, dn in (("event", "Event"), ("central", "Central")):
                y = np.array([F(x["median_relative_error"]) for x in c if int(x["steps"]) == st and x["differences"] == d]); y = y[np.isfinite(y)]; p = "Ch" + pre + NSTEP[st] + dn
                put(p, sig(100 * np.median(y), 2), repr(float(np.median(y))), src + f"[{st},{d}] median over seeds of median_relative_error (x100: %)"); put(p + "Worst", sig(100 * y.max(), 2), repr(float(y.max())), src + f"[{st},{d}] max over seeds (x100: %)")

# ---------------------------------------------------------------------------------------------------------------- Figure 4: time step
def timestep():
    T = R("timestep_cliff_summary"); src = "timestep_cliff_summary.csv"; Q = {"force_below_N": ("Force", 1), "base_velocity_jump_m_s": ("Vel", None), "shift_100ms_mm": ("Shift", None)}; g = {}
    for r in T:
        s, (q, d), h = SYS[r["system"]], Q[r["quantity"]], STEP[F(r["timestep_ms"])]; p = "Ts" + s + q + h; z = f"{src}[{r['system']},{r['timestep_ms']},{r['quantity']}]"; g[s, q, F(r["timestep_ms"])] = F(r["median"])
        f = (lambda v: fx(v, d)) if d is not None else (lambda v: sig(v, 2) if v >= 1e-3 else sci(v))
        put(p, f(F(r["median"])), r["median"], z); put(p + "Lo", f(F(r["lo"])), r["lo"], z); put(p + "Hi", f(F(r["hi"])), r["hi"], z)
        if (s + "Onsets") not in {k[2:] for k in M if k.startswith("Ts")}: put("Ts" + s + "Onsets", it(F(r["onsets"])), r["onsets"], z); put("Ts" + s + "Runs", it(F(r["runs"])), r["runs"], z)
    for s in SYS.values():
        for q in ("Force", "Vel", "Shift"): v = g[s, q, 5.0] / g[s, q, 0.25]; put("Ts" + s + q + "Ratio", fx(v, 2) if q == "Force" else fx(v, 1), repr(float(v)), src + " median(5 ms) / median(0.25 ms)")

# ---------------------------------------------------------------------------------------------------------------- Figure 2: robustness
def robustness():
    S = R("fig2_robustness"); src = "fig2_robustness.csv"; seen = set()
    for r in S:
        l = "Lag" if r["disturbance"] == "lag" else LEVEL[F(r["level"])]; p = "Rb" + EV[r["event"]] + TAPE[r["tape"]] + l + CTRL[r["controller"]]; z = f"{src}[{r['event']},{r['tape']},{r['disturbance']},{r['level']},{r['controller']}]"
        put(p, fx(F(r["survival_pct"]), 0), r["survival_pct"], z); put(p + "Lo", fx(F(r["survival_lo"]), 0), r["survival_lo"], z); put(p + "Hi", fx(F(r["survival_hi"]), 0), r["survival_hi"], z)
        k = (r["event"], r["tape"])
        if k not in seen:
            seen.add(k); p = "Rb" + EV[r["event"]] + TAPE[r["tape"]]; put(p + "Gain", fx(F(r["gain_start_pct"]), 1), r["gain_start_pct"], z); put(p + "GainSe", fx(F(r["gain_start_se"]), 1), r["gain_start_se"], z); put(p + "Time", fx(F(r["nominal_s"]), 3), r["nominal_s"], z)
            if np.isfinite(F(r["clearance_violation_sum_mm"])): put(p + "Viol", sig(F(r["clearance_violation_sum_mm"]), 2), r["clearance_violation_sum_mm"], z)
    put("RbSeeds", it(F(S[0]["seeds"])), S[0]["seeds"], src); put("RbRunsPerCell", it(F(S[0]["runs"])), S[0]["runs"], src); put("RbDraws", it(F(S[0]["runs"]) / F(S[0]["seeds"])), "runs/seeds", src)
    T = R("fig2_tests"); src = "fig2_tests.csv"; put("RbTests", it(len(T)), len(T), src + " rows"); G = {}
    for r in T: G.setdefault((r["event"], r["tape"], "lag" if r["disturbance"] == "lag" else F(r["level"]), r["controller"]), {}).setdefault(int(r["seed"]), []).append(r["status"] == "finish")
    sv = lambda *k: {s: 100 * np.mean(v) for s, v in G[k].items()}
    def paired(name, a, b, what):
        s = sorted(a); assert s == sorted(b); d = [a[i] - b[i] for i in s]; m = ms(d)[0]; lo, hi = boot(d); z = src + " paired over seeds, bootstrap: " + what
        put(name, fx(m, 0), repr(float(m)), z); put(name + "Lo", fx(lo, 0), repr(float(lo)), z); put(name + "Hi", fx(hi, 0), repr(float(hi)), z)
    for e, n in (("sprint-2m", "Sprint"), ("roller-sprint-2m", "Roller")):
        for l, ln in ((1e-3, "NoiseD"), (1e-2, "NoiseE")):
            for c, cn in (("open", "Open"), ("tvlqr", "Lqr")): paired("Rb" + n + "HalfMmMinusNano" + ln + cn, sv(e, "bk5e-04", l, c), sv(e, "bk1e-09", l, c), f"{e} survival bk5e-04 - bk1e-09, noise {l}, {c}")
            paired("Rb" + n + "LqrMinusOpen" + ln, sv(e, "bk1e-09", l, "tvlqr"), sv(e, "bk1e-09", l, "open"), f"{e} survival tvlqr - open, bk1e-09, noise {l}")
        paired("Rb" + n + "StartMinusNanoNoiseDOpen", sv(e, "ppo", 1e-3, "open"), sv(e, "bk1e-09", 1e-3, "open"), f"{e} survival start tape - bk1e-09, noise 1e-3, open")
        lag = [np.mean(list(sv(e, t, "lag", "tvlqr").values())) for t in TAPE]; put("Rb" + n + "LagLqrMin", fx(min(lag), 0), repr(min(lag)), src + f" {e} min over tapes, lag, tvlqr"); put("Rb" + n + "LagLqrMax", fx(max(lag), 0), repr(max(lag)), src + f" {e} max over tapes, lag, tvlqr")
        lag = [np.mean(list(sv(e, t, "lag", "open").values())) for t in TAPE]; put("Rb" + n + "LagOpenMax", fx(max(lag), 0), repr(max(lag)), src + f" {e} max over tapes, lag, open")
        hi = [np.mean(list(sv(e, t, 1e-2, "open").values())) for t in TAPE]; put("Rb" + n + "NoiseEOpenMax", fx(max(hi), 0), repr(max(hi)), src + f" {e} max over tapes, noise 1e-2, open")

# ---------------------------------------------------------------------------------------------------------------- optional 15-minute control run
def long_run():
    f = os.path.join(D, "table1_long.csv")
    if not os.path.exists(f): return False
    T = R("table1_long"); src = "table1_long.csv"
    if not T or not {"event", "method", "gain_start_pct", "gain_start_se"} <= set(T[0]): print("table1_long.csv has an unexpected layout: not exported", file=sys.stderr); return False
    for r in T:
        if r["method"] not in ME or r["event"] not in EV or r["method"] in ("ppo_network", "start_tape"): continue
        p = "Lg" + EV[r["event"]] + ME[r["method"]]; s = f"{src}[{r['event']},{r['method']}]"
        for k, q, d in (("Gain", "gain_start_pct", 2), ("GainSe", "gain_start_se", 2), ("Diff", "minus_ms_sqp_ms", 1), ("DiffLo", "minus_ms_sqp_lo", 1), ("DiffHi", "minus_ms_sqp_hi", 1), ("Runs", "runs", 0)):
            if q in r and r[q] not in ("", "nan"): put(p + k, fx(F(r[q]), d), r[q], s)
        for k, q in (("Slower", "seeds_slower_than_ms_sqp"), ("Faster", "seeds_faster_than_ms_sqp")):
            if q in r and r[q] not in ("", "nan"): put(p + k, it(F(r[q])), r[q], s)
    for r in R("table1_long_anytime"):
        if F(r["cpu_s"]) == 60.0 and r["method"] in ME and r["event"] in EV: put("Lg" + EV[r["event"]] + ME[r["method"]] + "GainSixty", fx(F(r["gain_start_pct"]), 2), r["gain_start_pct"], f"table1_long_anytime.csv[{r['event']},{r['method']},60]")
    U = [x for x in R("table1_long_runs") if x["cpu_s"] not in ("", "nan")]; c = [F(x["cpu_s"]) for x in U]
    put("LgRuns", it(len(U)), "count", "table1_long_runs.csv rows with cpu_s"); put("LgSeeds", it(len({x["seed"] for x in U})), "count", "table1_long_runs.csv distinct seeds")
    put("LgCpu", fx(max(c), 0), repr(max(c)), "table1_long_runs.csv max cpu_s"); put("LgCpuMin", fx(max(c) / 60, 0), repr(max(c) / 60), "table1_long_runs.csv max cpu_s / 60")
    for me in sorted({x["method"] for x in U}):
        v = [F(x["cpu_s"]) for x in U if x["method"] == me]; put("LgEarly" + ME[me], it(sum(t < 0.98 * max(c) for t in v)), "count", f"table1_long_runs.csv {me}: runs that stopped before 98 % of the budget"); put("LgRuns" + ME[me], it(len(v)), "count", f"table1_long_runs.csv {me}: runs")
    return True

def export():
    table1(); table2(); table3(); hand("table4_shadow_hand", "Sh"); hand("table4b_faive_hand", "Fa"); confusion(); anatomy(); chain(); timestep(); robustness(); lg = long_run()
    L = ["% GENERATED by scripts/export_latex_macros.py from data/*.csv. Do not edit. Sources: generated_numbers_audit.csv", "\\newif\\iflongrun\\longrun" + ("true" if lg else "false")]
    L += [f"\\newcommand{{\\{k}}}{{{v[0]}}}" for k, v in M.items()]
    A = [("macro", "printed", "raw", "source")] + [(k, v[0], v[1], v[2]) for k, v in M.items()]
    return "\n".join(L) + "\n", A, lg

if __name__ == "__main__":
    tex, A, lg = export()
    import io
    b = io.StringIO(); csv.writer(b, lineterminator="\n").writerows(A); aud = b.getvalue()
    if "--check" in sys.argv:
        ok = os.path.exists(OUT) and open(OUT, encoding="utf-8").read() == tex and os.path.exists(AUDIT) and open(AUDIT, encoding="utf-8").read() == aud
        print("generated_numbers.tex is", "up to date" if ok else "STALE", f"({len(M)} macros)"); sys.exit(0 if ok else 1)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w", encoding="utf-8", newline="\n").write(tex); open(AUDIT, "w", encoding="utf-8", newline="\n").write(aud)
    print(f"{OUT}: {len(M)} macros, 15-minute run {'included' if lg else 'not available (60-s budget only)'}")
