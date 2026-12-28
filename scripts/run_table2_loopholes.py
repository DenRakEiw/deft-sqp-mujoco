"""Table 2: how much time does each simulator artefact give to an optimiser? The event SQP is run again under five patched versions of the task (same budget and seeds as Table 1; solver constants before tuning).
run_table2_loopholes.py run <workers> [budget_s] | table"""
import sys
from common_run import *
from solvers.common import UNTUNED
PATCHES = {"com_finish": dict(com_finish=True), "upright": dict(max_tip=0), "self_limit": dict(self_limit="start"), "cylinder": dict(cylinder_wheels=True), "ramp": dict(ramp=2e-4)}; EVENTS = ("sprint-2m", "roller-sprint-2m"); SOLVER = "ms_sqp"

def job(key, event, seed, name, budget, exp="table2"):
    f = f"{ROOT}/data/raw/{exp}/{key}.json"
    if os.path.exists(f): return key, "skip"
    if os.path.exists(f"{ROOT}/data/raw/{exp}/STOP"): return key, "stopped"
    try:
        import env_wrap as W, baselines as B
        p = dict(PATCHES[name])
        if name == "self_limit":                                       # peak self-contact force may not exceed that of the network's own run
            a, i = B.start_tape(event, seed); r = W.Problem(event, seed, self_limit=1e9).roll(a); p["self_limit"] = max(1.0, r.selfforce * (1 + 1e-9)); i = dict(i, ppo_v=r.v if i["ppo_status"] == "finish" else None, ppo_selfforce=r.selfforce)
        else:
            try: a, i = B.patched_start(event, seed, p)
            except RuntimeError: json.dump(dict(event=event, seed=seed, name=name, status="no_start"), open(f, "w")); return key, "no start"
        k, m = solve_job(exp, key, event, seed, SOLVER, budget, patch=p, start=a, **UNTUNED)
        if os.path.exists(f): q = json.load(open(f)); q.update(name=name, start=clean(i)); json.dump(q, open(f, "w"))
        return k, m
    except Exception: return key, "ERROR " + traceback.format_exc()[-400:]
def table(exp="table2", base="mechanism_ref"):   # mechanism_ref: the unpatched runs of the same machine, date and settings (UNTUNED) as the patched ones
    """patched against unpatched optimisation on the same seeds. `cost_ms` > 0: the optimiser loses that much when the artefact is removed. The finish-line patch changes what is timed, so its two
    unpatched numbers are given as well: `retimed` = the unpatched optimum re-timed with the patched rule (a tape that breaks the patched rule or falls counts as failed)."""
    from stats import boot, ms, write
    import env_wrap as W, baselines as B
    R = results(exp); U = results(base); rows, out = [], []
    for q in R.values():
        e, s, n = q["event"], q["seed"], q["name"]; u = U.get(f"{e}_{s}_{SOLVER}"); r = dict(event=e, seed=s, artefact=n, status=q["status"], unpatched_s=u["v"] * TICK if u and u["status"] == "finish" else None, unpatched_start_s=u["v0"] * TICK if u and u["status"] == "finish" else None)
        if q["status"] == "finish":
            pv = q["start"].get("ppo_v"); r.update(ppo_status=q["start"]["ppo_status"], ppo_patched_s=pv * TICK if pv else None, start_s=q["v0"] * TICK, patched_s=q["v"] * TICK, self_limit=q["patch"].get("self_limit"))
            if u: x = W.Problem(e, s, **q["patch"]).roll(np.load(f"{ROOT}/data/raw/{base}/{e}_{s}_{SOLVER}.npz")["a"]); r.update(retimed_status=x.status, retimed_s=x.v * TICK if x.ok else None)
        rows.append(r)
    rows.sort(key=lambda r: (EVENTS.index(r["event"]), list(PATCHES).index(r["artefact"]), r["seed"])); write(f"{ROOT}/data/{exp}_runs.csv", rows)
    for e in EVENTS:
        for n in PATCHES:
            q = [r for r in rows if r["event"] == e and r["artefact"] == n]; ok = [r for r in q if r.get("patched_s") and r["unpatched_s"]]
            if not ok: continue
            d = [1e3 * (r["patched_s"] - r["unpatched_s"]) for r in ok]; g = [100 * (1 - r["patched_s"] / r["start_s"]) for r in ok]; h = [100 * (1 - r["unpatched_s"] / r["unpatched_start_s"]) for r in ok]; m, se = ms(d); lo, hi = boot(d); rt = [r for r in ok if r["retimed_s"]]; f = lambda k, z: float(np.mean([r[k] for r in z])) if z else float("nan")
            out.append(dict(event=e, artefact=n, seeds=len(q), start_found=len(ok), unpatched_s=f("unpatched_s", ok), patched_s=f("patched_s", ok), cost_ms=m, cost_se=se, cost_lo=float(lo), cost_hi=float(hi), gain_unpatched_pct=float(np.mean(h)), gain_patched_pct=float(np.mean(g)), unpatched_tape_survives=len(rt) / len(ok), retimed_s=f("retimed_s", rt), network_survives=sum(r["ppo_status"] == "finish" for r in ok) / len(ok)))
    write(f"{ROOT}/data/{exp}_loopholes.csv" if exp == "table2" else f"{ROOT}/data/{exp}_summary.csv", out)
if __name__ == "__main__" and sys.argv[1] == "table": table(*sys.argv[2:])
if __name__ == "__main__" and sys.argv[1] == "run":
    w = int(sys.argv[2]); bud = float(sys.argv[3]) if len(sys.argv) > 3 else 60.; exp = sys.argv[4] if len(sys.argv) > 4 else "table2"; seeds = EVAL_SEEDS if exp == "table2" else (201, 202); os.makedirs(f"{ROOT}/data/raw/{exp}", exist_ok=True); os.nice(19); t = time.time()
    J = [(f"{e}_{s}_{n}", e, s, n, bud, exp) for s in seeds for e in EVENTS for n in PATCHES if not (n == "cylinder" and e == "sprint-2m")]
    for n, (k, m) in enumerate(pool([(job, j, {}) for j in J], w)): print(f"{time.time() - t:7.0f}s {n + 1}/{len(J)} {k}: {m}", flush=True)
    print("done", flush=True)
