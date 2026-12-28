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
ME = {"ppo_network": "Ppo", "start_tape": "Start", "controller": "Ctrl", "raw_cma": "Cma", "raw_sa": "Sa", "desat_sa": "DesatSa", "fd_ilqr": "Ilqr", "fd_ilqr_speed": "IlqrSpeed", "fd_ms": "FdMs", "spline_ps": "SplinePs", "spline_cma": "SplineCma", "deft_then_sa": "DeftSa", "fd_ms_then_sa": "FdMsSa", "desat_ilqr": "DesatIlqr",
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
        if r["method"] in ("fd_ilqr", "ms_sqp", "raw_sa", "raw_cma", "fd_ms", "spline_ps", "spline_cma", "deft_then_sa", "fd_ms_then_sa") and F(r["cpu_s"]) in (10.0, 30.0, 60.0):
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
        if F(r["cpu_s"]) in (5.0, 10.0, 20.0, 60.0) and r["method"] in ("fd_ilqr", "fd_ilqr_speed", "ms_sqp", "spline_ps", "spline_cma"): put("AtGi" + ME[r["method"]] + CPU[F(r["cpu_s"])], fx(F(r["gain_start_pct"]), 1), r["gain_start_pct"], f"table3_unitree_g1_anytime.csv[{r['method']},{r['cpu_s']}]")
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
    if "spline_ps" in ro:
        sd = sorted(ro["ms_sqp"]); assert sd == sorted(ro["spline_ps"]) == sorted(ro["controller"]); z = tab + "_runs.csv paired over seeds, bootstrap: "
        d = sorted(ro["spline_ps"][i] - ro["ms_sqp"][i] for i in sd); put(pre + "SplinePsDiffMedian", fx(np.median(d), 0), repr(float(np.median(d))), z + "median(spline_ps - ms_sqp), deg")
        t = d[:-2]; lo, hi = boot(t); m = ms(t)[0]
        for k, v in (("", m), ("Lo", lo), ("Hi", hi)): put(pre + "SplinePsDiffTrim" + k, fx(v, 0), repr(float(v)), z + "spline_ps - ms_sqp without the two largest differences, deg")
        g = [ro["spline_ps"][i] - ro["controller"][i] for i in sd]; put(pre + "SplinePsGainMax", fx(max(g), 0), repr(float(max(g))), z + "largest gain of spline_ps over the start gait on one seed, deg")
        for o in sorted(ro):
            if o in ("spline_ps", "controller", "ms_sqp"): continue
            e = [ro["spline_ps"][i] - ro[o][i] for i in sd]; lo, hi = boot(e); m = ms(e)[0]
            for k, v in (("", m), ("Lo", lo), ("Hi", hi)): put(pre + "SplinePsVs" + ME[o] + k, fx(v, 0), repr(float(v)), z + f"spline_ps - {o}, deg")
        put(pre + "SplinePsGainMedian", fx(np.median(g), 0), repr(float(np.median(g))), z + "median gain of spline_ps over the start gait, deg")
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

# ---------------------------------------------------------------------------------------------------------------- tests, equal physics steps, tuning, speed of the servers
def pv(p):
    """p value, two significant digits; 20,000 draws give no smaller value than 5e-5"""
    return "n/a" if not np.isfinite(p) else fx(p, 2) if p >= .1 else sig(p, 2) if p >= 1e-3 else sci(p, 1)

def star(p):
    """mark of a difference with a Holm-adjusted p value below 0.05"""
    return "\\ensuremath{^{\\ast}}" if np.isfinite(p) and p < .05 else ""

def tests():
    for tab, pre in (("table1_benchmark", "Bm"), ("table1_long", "Lg"), ("table3_unitree_g1", "Gi"), ("table4_shadow_hand", "Sh"), ("table4b_faive_hand", "Fa")):
        n = 0
        for r in R(tab):
            if not np.isfinite(F(r["p_raw"])): continue
            p = pre + (EV[r["event"]] if "event" in r else "") + ME[r["method"]]; s = f"{tab}.csv[{r.get('event', '')},{r['method']}]"; k = "minus_ms_sqp_median_ms" if "minus_ms_sqp_median_ms" in r else "minus_ms_sqp_median_deg"; n += 1
            put(p + "PairedMedian", fx(F(r[k]), 1), r[k], s); put(p + "PRaw", pv(F(r["p_raw"])), r["p_raw"], s); put(p + "PHolm", pv(F(r["p_holm"])), r["p_holm"], s); put(p + "Star", star(F(r["p_holm"])), r["p_holm"], s + " star: p_holm < 0.05")
            if np.isfinite(F(r["sim_steps"])): put(p + "MSteps", fx(F(r["sim_steps"]) / 1e6, 2), r["sim_steps"], s + " / 1e6")
        put(pre + "TestFamily", it(n), n, tab + ".csv comparisons with ms_sqp in one Holm family")
    T = R("holm_primary_controls"); src = "holm_primary_controls.csv"; put("HpTests", it(len(T)), len(T), src + " rows"); put("HpSignificant", it(sum(int(r["significant_05"]) for r in T)), "count", src + " p_holm < 0.05")
    put("HpSignificantBetter", it(sum(int(r["significant_05"]) and F(r["advantage_mean"]) > 0 for r in T)), "count", src + " p_holm < 0.05 and ms_sqp better"); put("HpSignificantWorse", it(sum(int(r["significant_05"]) and F(r["advantage_mean"]) < 0 for r in T)), "count", src + " p_holm < 0.05 and ms_sqp worse")
    for r in T:
        p = "Hp" + {**EV, "g1": "Gi", "shadow": "Sh", "faive": "Fa"}[r["task"]]; s = f"{src}[{r['task']}] positive = ms_sqp better"; d = 1 if r["unit"] == "ms" else 0
        for k, q in (("Adv", "advantage_mean"), ("AdvLo", "advantage_lo"), ("AdvHi", "advantage_hi"), ("AdvMedian", "advantage_median")): put(p + k, fx(F(r[q]), d), r[q], s)
        put(p + "Better", it(F(r["seeds_better"])), r["seeds_better"], s); put(p + "Worse", it(F(r["seeds_worse"])), r["seeds_worse"], s); put(p + "PRaw", pv(F(r["p_raw"])), r["p_raw"], s); put(p + "PHolm", pv(F(r["p_holm"])), r["p_holm"], s); put(p + "Star", star(F(r["p_holm"])), r["p_holm"], s); put(p + "Seeds", it(F(r["seeds"])), r["seeds"], s)
    for r in R("hybrid_comparison"):
        p = "Hy" + ("Long" if r["table"] == "table1_long" else "") + EV[r["task"]]; s = f"hybrid_comparison.csv[{r['table']},{r['task']}] fd_ms_then_sa - deft_then_sa, ms"
        for k, q in (("Diff", "_ms"), ("DiffLo", "_lo"), ("DiffHi", "_hi"), ("DiffMedian", "_median_ms")): q = "fd_ms_then_sa_minus_deft_then_sa" + q; put(p + k, fx(F(r[q]), 1), r[q], s)
        put(p + "PRaw", pv(F(r["p_raw"])), r["p_raw"], s); put(p + "PHolm", pv(F(r["p_holm"])), r["p_holm"], s); put(p + "Star", star(F(r["p_holm"])), r["p_holm"], s); put(p + "FdSlower", it(F(r["seeds_fd_slower"])), r["seeds_fd_slower"], s); put(p + "FdFaster", it(F(r["seeds_fd_faster"])), r["seeds_fd_faster"], s)
    H = R("hybrid_comparison"); src = "hybrid_comparison.csv"
    for t, n in (("table1", ""), ("table1_long", "Long")):
        Q = [r for r in H if r["table"] == t]; put("Hy" + n + "Tests", it(len(Q)), len(Q), src + f"[{t}] rows"); put("Hy" + n + "Significant", it(sum(F(r["p_holm"]) < .05 and F(r["fd_ms_then_sa_minus_deft_then_sa_ms"]) < 0 for r in Q)), "count", src + f"[{t}] p_holm < 0.05 and fd_ms_then_sa faster")
        put("Hy" + n + "Nominal", it(sum(F(r["fd_ms_then_sa_minus_deft_then_sa_ms"]) < 0 for r in Q)), "count", src + f"[{t}] fd_ms_then_sa faster in the mean"); v = [-F(r["fd_ms_then_sa_minus_deft_then_sa_ms"]) for r in Q]; put("Hy" + n + "LeadMin", fx(min(v), 0), repr(min(v)), src + f"[{t}] smallest mean lead of fd_ms_then_sa, ms"); put("Hy" + n + "LeadMax", fx(max(v), 0), repr(max(v)), src + f"[{t}] largest mean lead of fd_ms_then_sa, ms")
        v = max(F(r["p_holm"]) for r in Q); put("Hy" + n + "PHolmMax", pv(v), repr(v), src + f"[{t}] largest p_holm")
    n = sum(len(R(t + "_runs")) for t in ("table1", "table1_long", "table3_unitree_g1", "table4_shadow_hand", "table4b_faive_hand")); put("AllRuns", it(n), n, "rows of the five *_runs.csv files (tapes, including the start gaits of the G1 and the hands)")
    c = sum(r["method"] == "controller" for t in ("table1", "table1_long", "table3_unitree_g1", "table4_shadow_hand", "table4b_faive_hand") for r in R(t + "_runs")); put("AllStartRuns", it(c), c, "rows with method controller in the five *_runs.csv files (stored start gaits, no optimiser)"); put("AllOptRuns", it(n - c), n - c, "AllRuns - AllStartRuns: optimiser runs")
    for t, pre in (("table1_benchmark", "Bm"), ("table1_long", "Lg"), ("table3_unitree_g1", "Gi"), ("table4_shadow_hand", "Sh"), ("table4b_faive_hand", "Fa")):
        for r in R(t):
            if r["method"] != "ms_sqp": continue
            p = pre + (EV[r["event"]] if "event" in r else "") + "DeftRho"; s = f"{t}.csv[{r.get('event', '')},ms_sqp] accepted steps with rho > 0"
            for k, q in (("Pct", "rho_positive_pct"), ("Se", "rho_positive_se"), ("Median", "rho_positive_median")): put(p + k, fx(F(r[q]), 1), r[q], s + ": " + {"Pct": "mean over the seeds (%)", "Se": "standard error", "Median": "median over the seeds (%)"}[k])

def equal_work():
    """Ew...Time: difference at equal CPU time. Ew...Work: at an equal number of executed physics steps (counted, no rescaling)"""
    T = R("equal_sim_work"); src = "equal_sim_work.csv"; W = {("table3_ppo", "g1"): "Gi", ("table4", "shadow"): "Sh", ("table4b", "faive"): "Fa"}; G = {}
    for e, n in EV.items(): W["table1", e] = n; W["table1_long", e] = "Long" + n
    for r in T:
        d = 1 if r["unit"] == "ms" else 0; p = "Ew" + W[r["experiment"], r["task"]] + ME[r["method"]] + "Vs" + ME[r["minus"]]; s = f"{src}[{r['experiment']},{r['task']},{r['method']},{r['minus']}]"; G[r["experiment"], r["task"], r["method"], r["minus"]] = r
        for k, q in (("Time", "equal_time"), ("Work", "equal_work")):
            put(p + k, fx(F(r[q]), d), r[q], s + " " + q); put(p + k + "Lo", fx(F(r[q + "_lo"]), d), r[q + "_lo"], s); put(p + k + "Hi", fx(F(r[q + "_hi"]), d), r[q + "_hi"], s)
            put(p + k + "Better", it(F(r[q + "_better"])), r[q + "_better"], s); put(p + k + "Median", fx(F(r[q + "_median"]), d), r[q + "_median"], s); put(p + k + "P", pv(F(r[q + "_p"])), r[q + "_p"], s)
            if r["minus"] == "ms_sqp": put(p + k + "PHolm", pv(F(r[q + "_p_holm"])), r[q + "_p_holm"], s + " Holm over the comparisons with ms_sqp of the experiment"); put(p + k + "Star", star(F(r[q + "_p_holm"])), r[q + "_p_holm"], s)
        put(p + "Seeds", it(F(r["seeds"])), r["seeds"], s); put(p + "MSteps", fx(F(r["million_steps"]), 2), r["million_steps"], s); put(p + "StepsRatio", fx(F(r["steps_ratio"]), 2), r["steps_ratio"], s + " median over seeds")
    # speed of the servers: ms_sqp repeated inside the same block (x100: %)
    L = R("load_check_hf"); src = "load_check_hf.csv"; g = {(r["experiment"], r["task"]): 100 * F(r["ratio_median"]) for r in L}; duck = [g["table1", e] for e in EV]
    put("EwDuckSpeedLo", fx(min(duck), 0), repr(min(duck)), src + " table1: smallest ratio_median (x100)"); put("EwDuckSpeedHi", fx(max(duck), 0), repr(max(duck)), src + " table1: largest ratio_median (x100)")
    for e, t, n in (("table3_ppo", "g1", "Gi"), ("table4", "shadow", "Sh"), ("table4b", "faive", "Fa")): put("Ew" + n + "Speed", fx(g[e, t], 0), repr(g[e, t]), src + f" {e}: ratio_median (x100)")
    n = sum(int(r["pairs"]) for r in L); m = sum(int(r["pairs"]) * F(r["ratio_mean"]) for r in L) / n; put("LcRuns", it(n), n, src + " repeated runs"); put("LcMean", fx(m, 3), repr(m), src + " mean ratio over all pairs"); v = max(F(r["ratio_sd"]) for r in L); put("LcSdMax", fx(v, 3), repr(v), src + " largest ratio_sd")
    zero = lambda lo, hi: F(lo) <= 0 <= F(hi); C = [("table1", e, "fd_ms") for e in EV] + [("table3_ppo", "g1", "fd_ilqr_speed"), ("table4", "shadow", "fd_ms"), ("table4b", "faive", "fd_ms")]; tm, wk = ([zero(G[e, t, c, "ms_sqp"][k + "_lo"], G[e, t, c, "ms_sqp"][k + "_hi"]) for e, t, c in C] for k in ("equal_time", "equal_work"))
    # primary family at an equal number of physics steps: Holm over the seven controls, sign as in holm_primary_controls.csv (positive = ms_sqp better)
    from stats import holm
    Q = [G[e, t, c, "ms_sqp"] for e, t, c in C]; ph = holm([F(r["equal_work_p"]) for r in Q]); z = "equal_sim_work.csv, same-solver control, equal physics steps, positive = ms_sqp better: "
    for (e, t, c), r, q in zip(C, Q, ph):
        p = "Hp" + W[e, t]; sg = 1 if r["unit"] == "ms" else -1; d = 1 if r["unit"] == "ms" else 0; a, lo, hi = sg * F(r["equal_work"]), *sorted((sg * F(r["equal_work_lo"]), sg * F(r["equal_work_hi"])))
        put(p + "AdvWork", fx(a, d), repr(a), z + t); put(p + "AdvWorkLo", fx(lo, d), repr(lo), z + t); put(p + "AdvWorkHi", fx(hi, d), repr(hi), z + t); put(p + "WorkPRaw", pv(F(r["equal_work_p"])), r["equal_work_p"], z + t); put(p + "WorkPHolm", pv(float(q)), repr(float(q)), z + t + ", Holm over the seven controls"); put(p + "WorkStar", star(float(q)), repr(float(q)), z + t)
        put(p + "StepsRatio", fx(F(r["steps_ratio"]), 2), r["steps_ratio"], z + t + ": physics steps of the control / of ms_sqp, median over seeds")
    put("HpWorkSignificant", it(sum(q < .05 for q in ph)), "count", z + "p_holm < 0.05"); v = [F(r["steps_ratio"]) for r in Q]; put("CtlStepsLo", fx(min(v), 1), repr(min(v)), z + "smallest steps_ratio"); put("CtlStepsHi", fx(max(v), 1), repr(max(v)), z + "largest steps_ratio")
    # how often a method is ahead of ms_sqp with p_holm < 0.05, over the seven benchmarks (Holm per experiment)
    B = [("table1", e) for e in EV] + [("table3_ppo", "g1"), ("table4", "shadow"), ("table4b", "faive")]
    for m in ("raw_cma", "raw_sa", "desat_sa", "spline_ps", "spline_cma", "fd_ilqr"):
        for k, n in (("equal_time", "Time"), ("equal_work", "Work")):
            c = sum(F(G[e, t, m, "ms_sqp"][k + "_p_holm"]) < .05 and (F(G[e, t, m, "ms_sqp"][k]) < 0) == (G[e, t, m, "ms_sqp"]["unit"] == "ms") for e, t in B); put("Cnt" + ME[m] + n, it(c), c, f"equal_sim_work.csv: benchmarks on which {m} is ahead of ms_sqp with p_holm < 0.05, {k}")
    md = [100 * F(r["ratio_median"]) for r in L]; put("LcMedianLo", fx(min(md), 0), repr(min(md)), src + " smallest ratio_median (x100)"); put("LcMedianHi", fx(max(md), 0), repr(max(md)), src + " largest ratio_median (x100)"); put("LcMin", fx(min(F(r["ratio_min"]) for r in L), 2), "min", src + " smallest ratio"); put("LcMax", fx(max(F(r["ratio_max"]) for r in L), 2), "max", src + " largest ratio")
    z = "same-solver control minus ms_sqp (equal_sim_work.csv): "; put("CtlTasks", it(len(tm)), len(tm), z + "benchmarks"); put("CtlOpenTime", it(sum(tm)), sum(tm), z + "intervals that contain zero at equal CPU time"); put("CtlOpenWork", it(sum(wk)), sum(wk), z + "intervals that contain zero at equal physics steps")

def tuning():
    import json
    S = R("baseline_tuning"); src = "baseline_tuning.csv"; put("TuMethods", it(len({r["method"] for r in S})), "count", src + " methods")
    for m in dict.fromkeys(r["method"] for r in S):
        Q = [r for r in S if r["method"] == m]; b, = [r for r in Q if r["chosen"] == "1"]; o = json.loads(b["options"]); p = "Tu" + ME[m]; put(p + "Settings", it(len(Q)), len(Q), src + f"[{m}] rows"); put(p + "Score", fx(F(b["score"]), 3), b["score"], src + f"[{m}] chosen")
        d, = [r for r in Q if r["stage"] == "1" and r["default"] == "1"]; put(p + "DefaultScore", fx(F(d["score"]), 3), d["score"], src + f"[{m}] default")
        if m == "spline_ps": put("SpSettings", it(len(Q)), len(Q), src + " rows"); put("SpDevSeeds", it(F(b["seeds"])), b["seeds"], src); put("SpBenchmarks", "7", 7, src + " benchmark columns")
        if "windows" in o: put(p + "Windows", "/".join(str(x) for x in o["windows"]), o["windows"], src + f"[{m}] chosen windows")
        put(p + "DevSeeds", it(F(b["seeds"])), b["seeds"], src + f"[{m}] seeds")
        put(p + "GiDefault", fx(F(d["g1"]), 1), d["g1"], src + f"[{m}] default setting, G1, mean gain over the development seeds (%)"); put(p + "GiChosen", fx(F(b["g1"]), 1), b["g1"], src + f"[{m}] chosen setting, G1, mean gain over the development seeds (%)")
        for k, n in (("mu0", "MuZero"), ("R", "InputR"), ("box", "Box"), ("clip", "Clip")):
            if k in o: put(p + n, f"{o[k]:.6f}".rstrip("0").rstrip("."), o[k], src + f"[{m}] chosen {k}")
        for k, n, q in (("every", "Knot", 0), ("lam", "Cand", 0), ("sigma0", "Sigma", 2), ("stall", "Stall", 0), ("anneal", "Anneal", 1), ("rounds", "Rounds", 0), ("block", "Block", 0), ("cool", "Cool", 3)):
            if k in o: put(p + n, fx(o[k], 1 if m == "spline_ps" and k == "sigma0" else q), o[k], src + f"[{m}] chosen {k}")
            if k in o and m == "spline_ps" and n in ("Knot", "Cand", "Sigma"): put("Sp" + n, fx(o[k], 1 if k == "sigma0" else 0), o[k], src + f"[{m}] chosen {k}")

def server_load():
    """disturbed runs (wall time / CPU time > 1.05) and the primary and hybrid comparisons without them; post hoc, uncorrected"""
    L = R("server_load"); src = "server_load.csv"; g = {"table1": "Bm", "table1_long": "Lg", "table3_unitree_g1": "Gi", "table4_shadow_hand": "Sh", "table4b_faive_hand": "Fa"}
    for t, pre in g.items():
        Q = [r for r in L if r["table"] == t]; n, d = sum(int(r["runs"]) for r in Q), sum(int(r["disturbed"]) for r in Q); v = [100 * int(r["disturbed"]) / int(r["runs"]) for r in Q]
        put("Ld" + pre + "Pct", fx(100 * d / n, 0), repr(100 * d / n), src + f"[{t}] disturbed runs (%)"); put("Ld" + pre + "PctMin", fx(min(v), 0), repr(min(v)), src + f"[{t}] smallest share of one method (%)"); put("Ld" + pre + "PctMax", fx(max(v), 0), repr(max(v)), src + f"[{t}] largest share of one method (%)")
    n, d = sum(int(r["runs"]) for r in L), sum(int(r["disturbed"]) for r in L); put("LdRuns", it(n), n, src + " optimiser runs"); put("LdDisturbed", it(d), d, src + " disturbed runs")
    for r in R("server_load_sensitivity"):
        p = ("Hp" if r["family"] == "primary" else "Hy" + ("Long" if r["table"] == "table1_long" else "")) + {**EV, "g1": "Gi", "shadow": "Sh", "faive": "Fa"}[r["task"]] + "Calm"; w = 0 if r["family"] == "hybrid" else 1; d = 1 if r["unit"] == "ms" else 0
        s = f"server_load_sensitivity.csv[{r['family']},{r['table']},{r['task']}] undisturbed pairs, " + ("positive = ms_sqp better" if w == 1 else "same sign as Hy...Diff: negative = fd_ms_then_sa faster")
        k = "Adv" if w == 1 else "Diff"; put(p + k, fx(F(r["calm_advantage_mean"]), d), r["calm_advantage_mean"], s); put(p + k + "Lo", fx(F(r["calm_advantage_lo"]), d), r["calm_advantage_lo"], s); put(p + k + "Hi", fx(F(r["calm_advantage_hi"]), d), r["calm_advantage_hi"], s)
        put(p + "Seeds", it(F(r["calm_seeds"])), r["calm_seeds"], s); put(p + "PRaw", pv(F(r["calm_p_raw"])), r["calm_p_raw"], s)

def export():
    table1(); table2(); table3(); hand("table4_shadow_hand", "Sh"); hand("table4b_faive_hand", "Fa"); confusion(); anatomy(); chain(); timestep(); robustness(); lg = long_run(); tests(); equal_work(); tuning(); server_load()
    for k in [k for k in M if k.endswith("PHolm")]:   # a p value at the floor of the permutation test (1/20,000 = 5e-5) is an upper bound: "<=" in place of "="
        sib = next((x for x in (k[:-5] + "PRaw", k[:-5] + "P") if x in M), None)
        if sib is None: continue
        try: fl = float(M[sib][1]) <= 5.0001e-5
        except (TypeError, ValueError): continue
        put(k + "Rel", "\\le" if fl else "=", M[sib][1], f"relation sign for {k}: <= if the raw p value {sib} is at the floor 5e-5 of the 20,000 draws"); put(k + "Le", "\\ensuremath{\\le}" if fl else "", M[sib][1], f"<= mark for {k} in table cells")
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
