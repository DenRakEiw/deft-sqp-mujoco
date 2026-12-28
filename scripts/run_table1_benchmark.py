"""Table 1: 4 events x eval seeds 101..130 x all solvers with the same CPU-time budget per run.   run_table1_benchmark.py run <workers> [budget_s] [exp] [method,method,...] | table [exp]"""
import sys
from common_run import *
METHODS = ("raw_cma", "raw_sa", "fd_ilqr", "desat_sa", "event_lp_naive", "event_lp_exact", "ms_slp", "ms_sqp", "ilqr_then_lp", "fd_ms", "spline_ps", "spline_cma", "deft_then_sa", "fd_ms_then_sa")   # ilqr_then_lp: FD-iLQR, then event LP; deft_then_sa / fd_ms_then_sa: DEFT-SQP / fd_ms, then raw_sa
LONG = ("raw_cma", "raw_sa", "fd_ilqr", "fd_ms", "desat_sa", "spline_ps", "spline_cma", "ms_sqp", "deft_then_sa", "fd_ms_then_sa", "event_lp_exact")
EVENTS = ("sprint-2m", "roller-sprint-2m", "hill-climb-1m5", "sock-heist-6m")
MARKS = (1, 2, 5, 10, 20, 30, 45, 60, 120, 300, 600, 900)

def table(exp="table1"):
    """per-run rows, summary and anytime curves. Times are continuous finish times (crossing interpolated inside the 5 ms tick); the official, tick-rounded times stand next to them.
    `gain_start` compares with the start tape on all seeds, `gain_ppo` only uses the seeds on which the network finishes by itself."""
    from stats import boot, correct, ms, paired, rho, rho_summary, write
    R = results(exp); rows, out, anyt = [], [], []
    for k, q in R.items():
        if q["status"] != "finish": rows.append(dict(event=q["event"], seed=q["seed"], method=q["solver"], status=q["status"])); continue
        i = q["info"]; rows.append(dict(event=q["event"], seed=q["seed"], method=q["solver"], status="finish", ppo_status=q["start"]["ppo_status"], start_vx=q["start"]["start_vx"], start_noise=q["start"]["start_noise"], start_s=q["v0"] * TICK, time_s=q["v"] * TICK, official_s=q["official_s"], iterations=q["iters"], cpu_s=q["cpu_s"], rollouts=q["rollouts"], sim_steps=q.get("sim_steps", float("nan")), active_columns=q["active"], fallbacks=i.get("fallbacks"), dead_before=q["start_desat"]["dead"], desat_difference=q["start_desat"]["difference"], rho_positive_pct=rho(q)))
    write(f"{ROOT}/data/{exp}_runs.csv", rows); H = {k: np.array(q["hist"]) for k, q in R.items() if q["status"] == "finish"}
    for e in EVENTS:
        Q = [r for r in rows if r["event"] == e and r["status"] == "finish"]
        if not Q: continue
        st = {r["seed"]: r for r in Q}; own = [s for s in st if st[s]["ppo_status"] == "finish"]; m, se = ms([st[s]["start_s"] for s in own]); m2, s2 = ms([r["start_s"] for r in st.values()])
        out.append(dict(event=e, method="ppo_network", runs=len(st), success_rate=len(own) / len(st), time_s=m, time_se=se)); out.append(dict(event=e, method="start_tape", runs=len(st), success_rate=1., time_s=m2, time_se=s2))
        ref = {r["seed"]: r["time_s"] for r in Q if r["method"] == "ms_sqp"}
        for k in METHODS:
            q = [r for r in Q if r["method"] == k]; n = sum(r["event"] == e and r["method"] == k for r in rows)
            if not q: continue
            g = [100 * (1 - r["time_s"] / r["start_s"]) for r in q]; p = [100 * (1 - r["time_s"] / r["start_s"]) for r in q if r["seed"] in own]; m, se = ms([r["time_s"] for r in q]); gm, gs = ms(g); lo, hi = boot(g); act = [r["active_columns"] for r in q if r["active_columns"] is not None]; dif = [1e3 * (r["time_s"] - ref[r["seed"]]) for r in q if r["seed"] in ref]; a, b = boot(dif) if dif else (float("nan"),) * 2
            out.append(dict(event=e, method=k, runs=n, success_rate=len(q) / n, time_s=m, time_se=se, official_s=float(np.mean([r["official_s"] for r in q])), gain_start_pct=gm, gain_start_se=gs, gain_start_lo=lo, gain_start_hi=hi, gain_ppo_pct=float(np.mean(p)) if p else float("nan"), seeds_ppo=len(p), active_columns_pct=100 * float(np.mean(act)) if act else float("nan"), s_per_iteration=float(np.mean([r["cpu_s"] / max(1, r["iterations"]) for r in q])), iterations=float(np.mean([r["iterations"] for r in q])), rollouts=float(np.mean([r["rollouts"] for r in q])), sim_steps=float(np.mean([r["sim_steps"] for r in q])),
                minus_ms_sqp_ms=float(np.mean(dif)) if dif else float("nan"), minus_ms_sqp_lo=float(a), minus_ms_sqp_hi=float(b), **paired(dif, "ms"), seeds_slower_than_ms_sqp=int(sum(d > 1e-6 for d in dif)), seeds_faster_than_ms_sqp=int(sum(d < -1e-6 for d in dif)), **rho_summary(q)))
            for t in MARKS:
                v = [100 * (1 - H[f"{e}_{r['seed']}_{k}"][H[f"{e}_{r['seed']}_{k}"][:, 0] <= t][-1, 1] / H[f"{e}_{r['seed']}_{k}"][0, 1]) for r in q]
                if t <= R[f"{e}_{q[0]['seed']}_{k}"]["budget_s"]: x, y = ms(v); anyt.append(dict(event=e, method=k, cpu_s=t, gain_start_pct=x, se=y))
    correct(out); [write(f"{ROOT}/data/{f}.csv", out) for f in (("table1_benchmark",) if exp == "table1" else (exp + "_summary", exp))]; write(f"{ROOT}/data/{exp}_anytime.csv", anyt)
if __name__ == "__main__" and sys.argv[1] == "table": table(*sys.argv[2:])
if __name__ == "__main__" and sys.argv[1] == "run":
    w = int(sys.argv[2]); bud = float(sys.argv[3]) if len(sys.argv) > 3 else 60.0; exp = sys.argv[4] if len(sys.argv) > 4 else "table1"; seeds = EVAL_SEEDS if exp == "table1" else EVAL_SEEDS[:15]; ms = sys.argv[5].split(",") if len(sys.argv) > 5 else METHODS if exp == "table1" else LONG
    run(exp, [dict(key=f"{e}_{s}_{m}", event=e, seed=s, solver=m, budget=bud) for s in seeds for e in EVENTS for m in ms], w)
