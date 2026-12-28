"""Phase 1c, Shadow Hand (default) or Faive Hand P0 (HAND=faive; 11 actuators, 15 seeds, files faive_* and table4b_faive_hand*) spinning a 60 g ball: contact cliff, saturation and solver comparison on another domain.
run_shadow_manipulation.py anatomy <workers> | chain <workers> | solve <workers> [budget_s] [dev] | table
-> data/shadow_anatomy_cliff.csv (cut around the first finger contact), shadow_onsets.csv, shadow_saturation.csv, shadow_chain_error.csv, table4_shadow_hand{,_runs,_anytime}.csv"""
import sys
from common_run import *
FAIVE = os.environ.get("HAND") == "faive"; SEEDS = tuple(range(101, 116 if FAIVE else 121)); METHODS = ("raw_cma", "raw_sa", "fd_ilqr", "fd_ms", "spline_ps", "spline_cma", "desat_sa", "desat_ilqr", "ms_sqp"); EXP, NAME, TAB = ("table4b", "faive", "table4b_faive_hand") if FAIVE else ("table4", "shadow", "table4_shadow_hand"); MARKS = (1, 2, 5, 10, 20, 30, 45)

def setup(seed):
    import shadow_env as H, shadow_solvers as S
    if FAIVE: import faive_env as V, faive_controller as C
    else: import shadow_controller as C; V = H
    P = V.Problem(seed); S.adapt(P); S.prepare(P); a, i = C.start_tape(P); r = P.keep(a); return H, S, P, a, i, r
def follow(H, P, a, state, k):
    """continues tape a from a full state at physics step k to the end -> end position (m), vertical turn rate (rad/s), angle, contact force of the first step, valid"""
    import mujoco
    m, d = P.m, P.d; mujoco.mj_setState(m, d, state, H.STATE); first = None; ok = True; an = 0.
    for q in range(k, H.T * H.DEC):
        d.ctrl[:] = a[q // H.DEC]; qq = d.qpos[P.oq + 3:P.oq + 7].copy(); mujoco.mj_step(m, d); first = first or (np.abs(d.efc_force[:d.nefc]).max() if d.nefc else 0., float(np.linalg.norm(d.qfrc_constraint[P.ov:P.ov + 3])), d.qvel[P.ov:P.ov + 6].copy())
        if (q + 1) % H.DEC == 0 and P.bad(d): ok = False
        an += H.turn(d.qpos[P.oq + 3:P.oq + 7], qq)
    R = np.zeros(9); mujoco.mju_quat2Mat(R, d.qpos[P.oq + 3:P.oq + 7]); o = d.qpos[P.oq:P.oq + 3].copy(), float(R.reshape(3, 3)[2] @ d.qvel[P.ov + 3:P.ov + 6]), float(an), first
    mujoco.mj_step(m, d, nstep=H.HOLD * H.DEC); return *o, ok and not P.bad(d) and P.held(d)
def anatomy(seed):
    """moves only the object along the contact normal so that a finger just touches it or just misses it at a contact onset, everything else unchanged"""
    import mujoco
    H, S, P, a, i, r = setup(seed); m, d = P.m, P.d; st = [P.snaps[0].copy()]; D = []; buf = np.zeros(P.ns)
    def rec(k, d): D.append(P.distances(st[-1][1:1 + m.nq], d)); mujoco.mj_getState(m, d, buf, H.STATE); st.append(buf.copy())          # D[k]: distances at the start of physics step k
    P.roll(a, rec=rec); D = np.array(D); ev = [(k if -D[k, g] < D[k - 1, g] else k - 1, g) for g in np.flatnonzero(P.finger) for k in range(1, (H.T - 1) * H.DEC) if D[k - 1, g] > 0 >= D[k, g]]; ev = sorted(set(ev)); rows, cuts = [], []
    def shifted(k, n, x): s = st[k].copy(); s[1 + P.oq:4 + P.oq] += x * n; return s
    def touches(k, g, n, x): mujoco.mj_setState(m, d, shifted(k, n, x), H.STATE); mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); mujoco.mj_collision(m, d); return any(P.obj in c and P.hand[g] in c for c in d.contact.geom[:d.ncon])
    for k, g in ev:
        n = P.distances(st[k][1:1 + m.nq], normals=True)[1][g]
        if not n.any(): continue
        x0 = D[k, g]; lo, hi = -x0 - 1e-4, -x0 + 1e-4                         # n points from the finger to the object
        if not touches(k, g, n, lo) or touches(k, g, n, hi): continue
        while hi - lo > 2e-11: mid = (lo + hi) / 2; lo, hi = (mid, hi) if touches(k, g, n, mid) else (lo, mid)
        z = (lo + hi) / 2; go = lambda y: follow(H, P, a, shifted(k, n, z + y), k); A, B, Q = go(1e-9), go(-1e-9), go(3e-9); deg = np.rad2deg; w = lambda f: f[3]
        rows.append(dict(seed=seed, physics_step=k, geom=P.gname[g], object_shift_mm=1e3 * abs(z), before_end_ms=2 * (H.T * H.DEC - k), jump_position_mm=1e3 * float(np.linalg.norm(B[0] - A[0])), jump_turn_rate_deg_s=float(deg(B[1] - A[1])), jump_angle_deg=float(deg(B[2] - A[2])), control_2nm_position_mm=1e3 * float(np.linalg.norm(Q[0] - A[0])), control_2nm_turn_rate_deg_s=float(deg(Q[1] - A[1])),
                         force_above_N=w(A)[1], force_below_N=w(B)[1], angular_momentum_step_uNms=float(1e6 * P.m.body_inertia[P.m.body("object").id][0] * np.linalg.norm(w(B)[2][3:] - w(A)[2][3:])), momentum_step_mNs=float(1e3 * P.m.body_mass[P.m.body("object").id] * np.linalg.norm(w(B)[2][:3] - w(A)[2][:3])), velocity_step_m_s=float(np.linalg.norm(w(B)[2][:3] - w(A)[2][:3])), turn_rate_step_deg_s=float(deg(np.linalg.norm(w(B)[2][3:] - w(A)[2][3:]))), both_valid=int(A[4] and B[4])))
        if len(rows) == 1:                                                                                                                                        # the first finger contact of the run: full cut
            for y in sorted([*np.linspace(-50e-6, 50e-6, 41)[np.arange(41) != 20], *(s * x for x in (1e-9, 1e-8, 1e-7, 1e-6) for s in (-1, 1))]): f = go(y); cuts.append(dict(seed=seed, geom=P.gname[g], distance_um=1e6 * y, end_x_mm=1e3 * f[0][0], end_y_mm=1e3 * f[0][1], end_z_mm=1e3 * f[0][2], end_shift_mm=1e3 * float(np.linalg.norm(f[0] - A[0])), end_turn_rate_deg_s=float(deg(f[1])), end_angle_deg=float(deg(f[2])), valid=int(f[4])))
        if len(rows) == 8: break
    P.keep(a); b, inf = H.desat_shadow(P, a); O = S.OneStep(P); sat = []; u = range(O.nz - P.nu, O.nz)
    for nm, tape in (("raw", a), ("desaturated", b)):
        P.keep(tape); lo, hi, use, act, _, (sc, sf) = H.desat_bounds(P, tape); f = np.array([np.abs(O.central(tape, t, 1e-6, u)[:, -P.nu:]).max(0) for t in range(H.T)])
        for j in range(P.nu): sat.append(dict(seed=seed, tape=nm, actuator=P.names[j], limited=float(1 - act[:, j].sum() / use[:, j].sum()), beyond_ctrlrange=float(sc[:, j].sum() / use[:, j].sum()), at_forcerange=float(sf[:, j].sum() / use[:, j].sum()), dead_columns=float((f[:, j] < 1e-9).mean()), max_qpos_difference=inf["difference"], fallback=int(inf["fallback"])))
    s = {f"{c}_{nm}": float(np.mean([q[k] for q in sat if q["tape"] == t])) for t, nm in (("raw", "before"), ("desaturated", "after")) for k, c in (("limited", "saturated"), ("beyond_ctrlrange", "ctrl_saturated"), ("at_forcerange", "force_saturated"), ("dead_columns", "dead_columns"))}; [c.update(s) for c in cuts]; return rows, cuts, sat
def chain(seed): sys.path.insert(0, ROOT + "/tests"); import test_shadow; return test_shadow.chain(seed)
def physics(P, a):
    X = []; p0 = P.snaps[0][1 + P.oq:4 + P.oq].copy()
    def rec(k, d): X.append((np.linalg.norm(d.qvel[P.ov:P.ov + 3]), np.linalg.norm(d.qvel[P.ov + 3:P.ov + 6]), np.abs(d.qvel[:P.nj]).max(), -min(0., d.contact.dist[:d.ncon].min()) if d.ncon else 0.))
    P.roll(a, rec=rec); x = np.max(X, 0); return dict(peak_object_speed_m_s=float(x[0]), peak_object_turn_rate_deg_s=float(np.rad2deg(x[1])), peak_joint_speed_rad_s=float(x[2]), deepest_penetration_mm=1e3 * float(x[3]), end_shift_mm=1e3 * float(np.linalg.norm(P.d.qpos[P.oq:P.oq + 3] - p0)))
def solve(exp, key, seed, method, budget):
    f = f"{ROOT}/data/raw/{exp}/{key}"
    if os.path.exists(f + ".json"): return key, "skip"
    try:
        t0 = time.time(); H, S, P, a, i, r = setup(seed); x0 = P.snaps[0].copy(); q = dict(seed=seed, method=method, start=i, v0=r.v, start_desat=H.desat_shadow(P, a)[1])
        if method == "controller": q.update(v=r.v); b = a
        else: o = S.SOLVERS[method](P, a, budget, seed); b = o.a; x = P.roll(b); assert x.ok and x.v == o.v, (x, o.v); q.update(v=o.v, hist=o.hist, iters=o.iters, cpu_s=o.cpu_s, rollouts=o.rollouts, sim_steps=o.sim_steps, active=o.active, info=o.info)
        q["end_desat"] = H.desat_shadow(P, b)[1]; q["physics"] = physics(P, b); np.savez_compressed(f + ".npz", a=b, v=q["v"], x0=x0); q["wall_s"] = time.time() - t0; json.dump(clean(q), open(f + ".tmp", "w")); os.replace(f + ".tmp", f + ".json"); return key, f"{H.V0 - r.v:.2f} -> {H.V0 - q['v']:.2f} deg"
    except Exception: return key, "ERROR " + traceback.format_exc()[-600:]
def table():
    from stats import boot, correct, ms, paired, rho, rho_summary, write
    V0 = 1000.; R = list(results(EXP).values()); ref = {q["seed"]: V0 - q["v"] for q in R if q["method"] == "ms_sqp"}
    rows = [dict(seed=q["seed"], method=q["method"], controller_status=q["start"]["own"], start_tries=q["start"]["tries"], start_deg=V0 - q["v0"], rotation_deg=V0 - q["v"], iterations=q.get("iters"), cpu_s=q.get("cpu_s"), rollouts=q.get("rollouts"), sim_steps=q.get("sim_steps"), active_columns=q.get("active"), fallbacks=(q.get("info") or {}).get("fallbacks"), start_dead=q["start_desat"]["dead"], end_ctrl_saturated=q["end_desat"]["ctrl_saturated"], end_force_saturated=q["end_desat"]["force_saturated"], desat_difference=max(q["start_desat"]["difference"], q["end_desat"]["difference"]), **q["physics"], rho_positive_pct=rho(q)) for q in R]
    rows.sort(key=lambda r: (("controller", *METHODS).index(r["method"]), r["seed"])); write(f"{ROOT}/data/{TAB}_runs.csv", rows); out = []; any_ = []
    for k in ("controller", *METHODS):
        q = [r for r in rows if r["method"] == k]
        if not q: continue
        m, se = ms([r["rotation_deg"] for r in q]); g = [r["rotation_deg"] - r["start_deg"] for r in q]; gm, gs = ms(g); lo, hi = boot(g); d = [r["rotation_deg"] - ref[r["seed"]] for r in q if r["seed"] in ref]; a, b = boot(d) if d else (float("nan"),) * 2; av = lambda c: float(np.mean([r[c] for r in q])) if q[0][c] is not None else float("nan")
        out.append(dict(method=k, seeds=len(q), success_rate=float(np.mean([r["controller_status"] == "finish" for r in q])) if k == "controller" else 1., rotation_deg=m, rotation_se=se, gain_deg=gm, gain_se=gs, gain_lo=float(lo), gain_hi=float(hi), minus_ms_sqp_deg=float(np.mean(d)) if d else float("nan"), minus_ms_sqp_lo=float(a), minus_ms_sqp_hi=float(b), **paired(d, "deg"), seeds_better_than_ms_sqp=int(np.sum(np.array(d) > 0)), iterations=av("iterations"), rollouts=av("rollouts"), sim_steps=av("sim_steps"), active_columns_pct=100 * av("active_columns"), ctrl_saturated_pct=100 * av("end_ctrl_saturated"), force_saturated_pct=100 * av("end_force_saturated"), end_shift_mm=av("end_shift_mm"), **{c: max(r[c] for r in q) for c in ("peak_object_speed_m_s", "peak_object_turn_rate_deg_s", "peak_joint_speed_rad_s", "deepest_penetration_mm")}, **rho_summary(q)))
        H = [np.array(x["hist"]) for x in R if x["method"] == k and x.get("hist")]
        if H: any_ += [dict(method=k, cpu_s=t, gain_deg=x, se=y) for t in MARKS for x, y in [ms([h[0, 1] - h[h[:, 0] <= t][-1, 1] for h in H])]]
    correct(out); write(f"{ROOT}/data/{TAB}.csv", out); write(f"{ROOT}/data/{TAB}_anytime.csv", any_)
if __name__ == "__main__":
    c = sys.argv[1]; w = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    if c in ("anatomy", "chain"): from stats import write; os.nice(19)
    if c == "anatomy":
        L = list(pool([(anatomy, (s,), {}) for s in SEEDS], w))
        for n, f in enumerate((NAME + "_onsets", NAME + "_anatomy_cliff", NAME + "_saturation")): write(f"{ROOT}/data/{f}.csv", sorted((x for l in L for x in l[n]), key=lambda r: r["seed"]))
    if c in ("anatomy", "chain"): write(f"{ROOT}/data/{NAME}_chain_error.csv", sorted((x for l in pool([(chain, (s,), {}) for s in SEEDS[:10]], w) for x in l), key=lambda r: (r["seed"], r["steps"])))
    if c == "solve":
        bud = float(sys.argv[3]) if len(sys.argv) > 3 else 45.; dev = len(sys.argv) > 4; exp = "smoke_" + NAME if dev else EXP; os.makedirs(f"{ROOT}/data/raw/{exp}", exist_ok=True); os.nice(19); t = time.time()
        for n, (k, x) in enumerate(pool([(solve, (exp, f"{s}_{k}", s, k, bud), {}) for s in ((201, 202) if dev else SEEDS) for k in ("controller", *METHODS)], w)): print(f"{time.time() - t:6.0f}s {n + 1} {k}: {x}", flush=True)
    elif c == "table": table()
