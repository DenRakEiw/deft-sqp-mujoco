"""Phase 1b, Unitree G1 (29 actuators, 33 kg): do the same mechanisms appear on another robot without foot meshes, and do the solvers rank the same?
run_g1_cross_morphology.py anatomy <workers> | solve <workers> [budget_s] [dev] | table | plot
-> data/g1_anatomy_cliff.csv, g1_anatomy_cut.csv, g1_saturation.csv, table3_unitree_g1.csv, table3_unitree_g1_runs.csv, figures/fig3_unitree_g1"""
import sys
from common_run import *
SEEDS = tuple(range(101, 121)); METHODS = ("raw_cma", "raw_sa", "fd_ilqr", "fd_ilqr_speed", "spline_ps", "spline_cma", "desat_sa", "ms_sqp")
PPO = os.environ.get("G1_START", "ppo") == "ppo"; TAG = "" if PPO else "_gait"; EXP = "table3_ppo" if PPO else "table3"   # start controller: G1_START=ppo (main result) or the hand-written phase gait (second start, files *_gait)

def setup(seed):
    import g1_env as G, g1_controller as C, g1_solvers as S
    S.adapt(); P = S.prepare(G.Problem(seed)); a, i = (__import__("g1_policy") if PPO else C).start_tape(P); r = P.keep(a); return G, C, S, P, np.array(a[:r.n], np.float32), i, r
def progress_at(P, state, a, k0, K, rec=None):
    """continues tape a from a full state at substep k0 (global count) and returns the pelvis progress after substep K"""
    import mujoco, g1_env as G
    m, d = P.m, P.d; mujoco.mj_setState(m, d, state, G.STATE); n = len(a); T = lambda t: P.target(a[min(t, n - 1)]) if t >= 0 else P.pose; first = None
    for k in range(k0, K + 1):
        t = k // G.DEC; d.ctrl[:] = T(t - 1) if k % G.DEC < P.lag[t] else T(t); mujoco.mj_step(m, d)
        if first is None: first = (d.qvel.copy(), P.clear(d), d.ncon, d.qfrc_constraint[2])
        if P.bad(d) and k % G.DEC == G.DEC - 1: return np.nan, first
    return float(d.qpos[0] - P.x0), first
def anatomy(seed, cut):
    """raises or lowers the whole robot so that one end point of one foot capsule stands dz above the floor at a contact onset, and follows the consequence to the finish substep"""
    import mujoco
    G, C, S, P, a, i, r = setup(seed); K = int(r.v); st, cl = [], []; buf = np.zeros(P.ns); m, d = P.m, P.d
    def rec(k, d): mujoco.mj_getState(m, d, buf, G.STATE); st.append(buf.copy()); cl.append(P.clear(d))
    P.roll(a, rec=rec); st = [P.snaps[0].copy()] + st; cl = np.array(cl); ev, rows, cuts = [], [], []                                           # cl[k]: clearance at the start of substep k
    for g in range(28):
        for k in range(1, min(len(cl), K - 4)):
            if cl[k - 1, g] > 0 >= cl[k, g]: q = k if -cl[k, g] < cl[k - 1, g] else k - 1; ev.append((abs(cl[q, g]), q, g))
    ev = [e for e in sorted(ev) if e[0] < 2e-3 and e[1] > 2][:12]
    def go(k, g, dz, full=False): s = st[k].copy(); s[3] += dz - cl[k, g]; o = progress_at(P, s, a, k, K); return o if full else o[0]                      # state vector: time, qpos (x, y, z, ...)
    for shift, k, g in ev:
        (x1, f1), (x0, f0) = go(k, g, 1e-9, True), go(k, g, -1e-9, True); x3 = go(k, g, 3e-9)
        if not np.isfinite([x1, x0, x3]).all(): continue
        rows.append(dict(seed=seed, substep=k, capsule=G.FEET[g % 14], end="front" if g < 14 else "back", shift_mm=1e3 * shift, before_finish_ms=5 * (r.v - k), normal_speed_m_s=float((cl[k, g] - cl[k - 1, g]) / G.DT), jump_mm=1e3 * (x0 - x1), control_2nm_mm=1e3 * (x3 - x1), contacts_above=f1[2], contacts_below=f0[2], pelvis_dvz_m_s=float(f0[0][2] - f1[0][2]), max_joint_dv_rad_s=float(np.abs(f0[0][6:] - f1[0][6:]).max()), vertical_force_step_N=float(f0[3] - f1[3])))
    if cut and rows:
        e = sorted(rows, key=lambda q: abs(q["jump_mm"]))[len(rows) // 2]; g = G.FEET.index(e["capsule"]) + 14 * (e["end"] == "back"); x_ref = go(e["substep"], g, 1e-9)
        for dz in np.concatenate([np.linspace(-20e-6, 20e-6, 81), [-1e-9, 1e-9]]): cuts.append(dict(seed=seed, substep=e["substep"], capsule=e["capsule"], end=e["end"], clearance_m=float(dz), progress_mm=1e3 * (go(e["substep"], g, dz) - x_ref)))
    O = S.OneStep(P); u = list(range(O.ns, O.ns + G.NU)) + list(range(O.nz - G.NU, O.nz)); sat = []; b, inf = G.desat_g1(P, a)
    for nm, tape in (("raw", a), ("desaturated", b)):
        P.keep(tape); side = S.sides(P, tape)[0]; lo, hi, use, act, _ = G.desat_bounds(P, tape); f = np.zeros((r.n, G.NU))
        for t in range(1, r.n):                                                                                       # effect of a step of 1e-4 rad towards the inside of the servo range on the state after the step
            ref = O.call(t, None, tape)
            for j in range(G.NU):
                for tt, c in ((t, O.nz - G.NU + j), (t - 1, O.ns + j)): sd = side[tt, j] or 1; z = np.zeros(O.nz); z[c] = 1e-4 * (sd if nm == "desaturated" else -np.sign(tape[tt, j]) or 1); f[tt, j] = max(f[tt, j], np.abs(O.call(t, z, tape, ref)).max())
        for j in range(G.NU): v = use[:-1, j] > 0; sat.append(dict(seed=seed, tape=nm, joint=P.names[j], effort_limit=P.lim[j], saturated_substeps=float(1 - act[:, j].sum() / use[:, j].sum()), dead_columns=float((f[:-1, j][v] < 1e-10).mean()), state_difference=inf["difference"], fallback=int(inf["fallback"])))
    return rows, cuts, sat
def chain(seed): sys.path.insert(0, ROOT + "/tests"); import test_g1; return test_g1.chain(seed)
def torque_limit():
    """one step of the G1 in free flight, knee turning at 1 rad/s: knee velocity after the step against the demanded torque, close to the limit"""
    import copy, mujoco, g1_env as G
    P = G.Problem(201); j = P.names.index("left_knee_joint"); I = mujoco.mjtIntegrator; out = []; q = P.q0.copy(); q[2] += 1; b = -P.kp[j] * q[7 + j] - P.kv[j]
    for nm, it in (("implicitfast", I.mjINT_IMPLICITFAST), ("implicit", I.mjINT_IMPLICIT), ("Euler", I.mjINT_EULER)):
        for h in (.005, .002, .001, .0005):
            m = copy.copy(P.m); m.opt.integrator = it; m.opt.timestep = h; d = mujoco.MjData(m)
            for e in np.concatenate([np.linspace(-20, 20, 41)[np.arange(41) != 20], [-1e-6, 1e-6]]): mujoco.mj_resetData(m, d); d.qpos[:] = q; d.qvel[6 + j] = 1.; d.ctrl[:] = q[7:]; d.ctrl[j] = (P.lim[j] + e - b) / P.kp[j]; mujoco.mj_step(m, d); out.append(dict(integrator=nm, timestep_s=h, torque_minus_limit_Nm=float(e), knee_velocity_rad_s=float(d.qvel[6 + j])))
    return out
def lead(P, a):
    """pelvis and whole-body centre of mass at the finish: progress of both since the start (m) and time at which the centre of mass itself has covered the distance"""
    import mujoco, g1_env as G
    X = []; r = P.roll(a, rec=lambda k, d: X.append((d.qpos[0] - P.x0, d.subtree_com[1, 0]))); d = P.d; mujoco.mj_kinematics(P.m, d); mujoco.mj_comPos(P.m, d); X = np.array(X); w = r.v - int(r.v); c = np.append(X[:, 1], d.subtree_com[1, 0]) - X[0, 1]; k = int(r.v); return float(c[k] + w * (c[k + 1] - c[k]))
def physics(P, a):
    """plausibility of a run: highest pelvis speed, highest joint speed relative to the motor rating, deepest penetration, highest contact force"""
    import mujoco
    X = []
    def rec(k, d): X.append((np.linalg.norm(d.qvel[:3]), (np.abs(d.qvel[6:]) / P.vlim).max(), -min(0., d.contact.dist[:d.ncon].min()) if d.ncon else 0., np.abs(d.efc_force[:d.nefc]).max() if d.nefc else 0.))
    P.roll(a, rec=rec); x = np.max(X, 0); return dict(peak_pelvis_speed_m_s=float(x[0]), peak_joint_speed_ratio=float(x[1]), deepest_penetration_mm=1e3 * float(x[2]), peak_constraint_force_N=float(x[3]))
def solve(exp, key, seed, method, budget):
    f = f"{ROOT}/data/raw/{exp}/{key}"
    if os.path.exists(f + ".json"): return key, "skip"
    try:
        t0 = time.time(); G, C, S, P, a, i, r = setup(seed); q = dict(seed=seed, method=method, start=i, v0=r.v, lead0=lead(P, a), start_desat=G.desat_g1(P, a)[1])
        if method == "controller": q.update(v=r.v, com=q["lead0"]); b = a
        else: o = S.SOLVERS[method](P, a, budget, seed); b = o.a; x = P.roll(b); assert x.ok and x.v == o.v; q.update(v=o.v, hist=o.hist, iters=o.iters, cpu_s=o.cpu_s, rollouts=o.rollouts, sim_steps=o.sim_steps, active=o.active, info=o.info, com=lead(P, b), end_desat=G.desat_g1(P, b)[1])
        q["physics"] = physics(P, b); q["official_s"] = float(np.ceil(q["v"])) * TICK; np.savez_compressed(f + ".npz", a=b, v=q["v"]); q["wall_s"] = time.time() - t0; json.dump(clean(q), open(f + ".tmp", "w")); os.replace(f + ".tmp", f + ".json"); return key, f"{r.v:.3f} -> {q['v']:.3f}"
    except Exception: return key, "ERROR " + traceback.format_exc()[-500:]
def table():
    from stats import boot, correct, ms, paired, rho, rho_summary, write
    R = list(results(EXP).values()); rows, out = [], []; ref = {q["seed"]: q["v"] * TICK for q in R if q["method"] == "ms_sqp"}
    for q in R: rows.append(dict(seed=q["seed"], method=q["method"], controller_status=q["start"]["own"], start_noise=q["start"]["start_noise"], start_s=q["v0"] * TICK, time_s=q["v"] * TICK, official_s=q["official_s"], iterations=q.get("iters"), cpu_s=q.get("cpu_s"), rollouts=q.get("rollouts"), sim_steps=q.get("sim_steps"), active_columns=q.get("active"), fallbacks=(q.get("info") or {}).get("fallbacks"), start_dead=q["start_desat"]["dead"], start_saturated=q["start_desat"]["saturated"], end_saturated=(q.get("end_desat") or q["start_desat"])["saturated"], desat_difference=max(q["start_desat"]["difference"], (q.get("end_desat") or q["start_desat"])["difference"]), pelvis_progress_m=1.2, com_progress_m=q["com"], pelvis_minus_com_mm=1e3 * (1.2 - q["com"]), **q["physics"], rho_positive_pct=rho(q)))
    rows.sort(key=lambda r: (("controller", *METHODS).index(r["method"]), r["seed"])); write(f"{ROOT}/data/table3_unitree_g1{TAG}_runs.csv", rows)
    for k in ("controller", *METHODS):
        q = [r for r in rows if r["method"] == k]
        if not q: continue
        g = [100 * (1 - r["time_s"] / r["start_s"]) for r in q]; m, se = ms([r["time_s"] for r in q]); gm, gs = ms(g); lo, hi = boot(g); d = [1e3 * (r["time_s"] - ref[r["seed"]]) for r in q if r["seed"] in ref]; a, b = boot(d) if d else (float("nan"),) * 2; act = [r["active_columns"] for r in q if r["active_columns"] is not None]; lm, ls = ms([r["pelvis_minus_com_mm"] for r in q]); av = lambda c: float(np.mean([r[c] for r in q])) if q[0][c] is not None else float("nan")
        out.append(dict(method=k, seeds=len(q), success_rate=float(np.mean([r["controller_status"] == "finish" for r in q])) if k == "controller" else 1., time_s=m, time_se=se, official_s=av("official_s"), gain_start_pct=gm, gain_start_se=gs, gain_start_lo=float(lo), gain_start_hi=float(hi), minus_ms_sqp_ms=float(np.mean(d)) if d else float("nan"), minus_ms_sqp_lo=float(a), minus_ms_sqp_hi=float(b), **paired(d, "ms"), iterations=av("iterations"), rollouts=av("rollouts"), sim_steps=av("sim_steps"), active_columns_pct=100 * float(np.mean(act)) if act else float("nan"), saturated_pct=100 * av("end_saturated"), pelvis_minus_com_mm=lm, pelvis_minus_com_se=ls, **{k2: max(r[k2] for r in q) for k2 in ("peak_pelvis_speed_m_s", "peak_joint_speed_ratio", "deepest_penetration_mm")}, **rho_summary(q)))
    correct(out); write(f"{ROOT}/data/table3_unitree_g1{TAG}.csv", out); any_ = []
    for k in METHODS:
        H = [np.array(q["hist"]) for q in R if q["method"] == k]
        for t in (1, 2, 5, 10, 20, 30, 45, 60): x, y = ms([100 * (1 - h[h[:, 0] <= t][-1, 1] / h[0, 1]) for h in H]); any_.append(dict(method=k, cpu_s=t, gain_start_pct=x, se=y))
    write(f"{ROOT}/data/table3_unitree_g1{TAG}_anytime.csv", any_)
if __name__ == "__main__":
    c = sys.argv[1]
    if c == "anatomy":
        from stats import write
        write(f"{ROOT}/data/g1_torque_limit_jump.csv", torque_limit()); os.nice(19); L = list(pool([(anatomy, (s, s < 107), {}) for s in SEEDS], int(sys.argv[2])))
        for n, f in enumerate(("g1_anatomy_cliff", "g1_anatomy_cut", "g1_saturation")): write(f"{ROOT}/data/{f}{TAG}.csv", sorted((x for l in L for x in l[n]), key=lambda r: r["seed"]))
        write(f"{ROOT}/data/g1_chain_error{TAG}.csv", sorted((x for l in pool([(chain, (s,), {}) for s in SEEDS[:10]], int(sys.argv[2])) for x in l), key=lambda r: (r["seed"], r["steps"])))
    elif c == "solve":
        w = int(sys.argv[2]); bud = float(sys.argv[3]); dev = len(sys.argv) > 4; exp = "smoke_g1" if dev else EXP; os.makedirs(f"{ROOT}/data/raw/{exp}", exist_ok=True); os.nice(19); t = time.time()
        for n, (k, m) in enumerate(pool([(solve, (exp, f"{s}_{k}", s, k, bud), {}) for s in ((201, 202) if dev else SEEDS) for k in ("controller", *METHODS)], w)): print(f"{time.time() - t:6.0f}s {n + 1} {k}: {m}", flush=True)
    elif c == "table": table()
    else: import plot_fig3; plot_fig3.main()
