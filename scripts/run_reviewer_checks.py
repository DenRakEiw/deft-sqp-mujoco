"""Extra measurements asked for in notes/befunde_racetape_2512.md (parts A and C), on our own baselines and evaluation seeds only.
run_reviewer_checks.py timestep <workers> [duck,humanoid,g1] | chain <workers> | confusion
timestep   data/timestep_cliff.csv   the same contact onsets with physics steps of 5 .. 0.25 ms: (i) what happens AT the contact in the first step (normal force, velocity), (ii) what it does to the run later.
           Start states, action tape and the 5-ms control/servo period are the same for every step size; only the integration in between gets finer.
chain      data/chain_error.csv      product of the one-step Jacobians against the simulator
confusion  data/contact_confusion.csv  contact rule per class, from data/fig1_b_contacts.csv"""
import csv, sys
from common_run import *
import ctypes as C
SUB = (1, 2, 5, 10, 20); EV = ("sprint-2m", "roller-sprint-2m", "hill-climb-1m5", "sock-heist-6m"); HUM = "/mnt/f/hf_duck/mdc-070/.venv/Lib/site-packages/mujoco_warp/test_data/humanoid/humanoid.xml"

def first_step(m, d0, geom, h, setz):
    """one physics step of length h from d0, clearance +1 nm and -1 nm -> per side: normal force on geom, velocity after the step"""
    import mujoco
    out = []; keep = m.opt.timestep; m.opt.timestep = h
    for dz in (1e-9, -1e-9):
        d = mujoco.MjData(m); mujoco.mj_copyData(d, m, d0); setz(d, dz); mujoco.mj_step(m, d); f = np.zeros(6); n = 0.
        for i in range(d.ncon):
            if geom in d.contact.geom[i]: mujoco.mj_contactForce(m, d, i, f); n += f[0]
        out.append((n, d.qvel.copy()))
    m.opt.timestep = keep; (fa, va), (fb, vb) = out; return dict(force_above_N=fa, force_below_N=fb, impulse_jump_Ns=(fb - fa) * h, base_velocity_jump_m_s=float(np.linalg.norm((vb - va)[:3])))

def kernel():
    """the duck kernel with a variable number of physics steps per 5-ms servo period (one line differs from src/arena_step.c)"""
    import env_wrap as W, subprocess, hashlib, mujoco
    s = open(W.__file__.replace("env_wrap.py", "arena_step.c")).read(); a = "if (c->ramp <= 0) { mj_step(m, d); return; }"; assert s.count(a) == 1
    s = s.replace(a, "if (c->ramp <= 0) { for (int q = 0; q < SUBSTEPS; q++) mj_step(m, d); return; }").replace("#define RING 7", "#define RING 7\nint SUBSTEPS = 1;"); assert "int SUBSTEPS" in s
    b = f"/tmp/arena_dt_{hashlib.sha256(s.encode()).hexdigest()[:12]}"; M = os.path.dirname(mujoco.__file__); L0 = W.lib()
    if not os.path.exists(b + ".so"):
        c, t = f"{b}.{os.getpid()}.c", f"{b}.{os.getpid()}"; open(c, "w").write(s); subprocess.run(["gcc", "-O2", "-ffp-contract=off", "-shared", "-fPIC", "-I", M + "/include", c, "-o", t, M + "/libmujoco.so.3.10.0", "-lm", "-Wl,-rpath," + M], check=True); os.replace(t, b + ".so"); os.remove(c)
    L = C.CDLL(b + ".so")
    for f in ("roll", "snap_init", "snap_free", "snap_set", "snap_copy", "margin_count"): getattr(L, f).argtypes = getattr(L0, f).argtypes; getattr(L, f).restype = getattr(L0, f).restype
    return L

def duck(ev, seed):
    """floor contacts that begin exactly at the start of a control step in the last 1.2 s"""
    import mujoco; from run_fig1_anatomy import setup, lifted
    W, P, a, r0 = setup(ev, seed); L = kernel(); m = P.m; gs = [g for g in range(P.ncourse0) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_contype[g] | m.geom_conaffinity[g]]
    P.set_events(gs, []); lo = max(P.NS, r0.n - 60); N = 4 * (r0.n - lo); r = P.rec(N, "marg", "prog"); P.roll(a, lo, rec=r); kT = int(np.floor(r0.v - 1e-12)) + 4 * P.NS - 4 * lo; f = r.marg[:kT + 1, 2 * P.nlim::3]; sp = W.Snap(); P.L.snap_init(C.byref(sp), P.ma); out = []; base = P.L
    for g in range(len(gs)):
        for k in range(4, kT - 24, 4):                                          # at least 100 ms before the finish
            if not f[k, g] < 0 <= f[k - 1, g]: continue
            t = lo + k // 4; K = kT - k; z = P.rec(4 * (r0.n - t), "marg", "prog"); col = 2 * P.nlim + 3 * g; l, h = 0., max(1e-6, -2 * f[k, g] + 1e-6)
            def clear(dz): P.roll(a, t, frm=lifted(W, P, t, dz, sp), rec=z, t1=t + 1); return z.marg[0, col]
            if clear(h) <= 0: continue
            for _ in range(60):
                c = (l + h) / 2; l, h = (l, c) if clear(c) > 0 else (c, h)
                if h - l < 1e-14: break
            zc = h; d0 = mujoco.MjData(m); W.lib_copy(d0, m, P.snaps[t].d)
            def setz(d, dz): d.qpos[P.freeq + 2] += zc + dz
            for n in SUB:
                x = []; q = first_step(m, d0, gs[g], .005 / n, setz)
                for dz in (1e-9, -1e-9, 3e-9):
                    s0 = lifted(W, P, t, zc + dz, sp); C.c_int.in_dll(L, "SUBSTEPS").value = n; m.opt.timestep = .005 / n; z.prog[:] = np.nan; P.L = L
                    try: P.roll(a, t, frm=s0, rec=z, t1=r0.n)
                    finally: P.L = base; m.opt.timestep = .005
                    x.append((z.prog[19], z.prog[K]))
                out.append(dict(system="duck " + ev, seed=seed, onset=f"{t}:{P.geom_name[gs[g]]}", timestep_ms=5 / n, approach_speed_m_s=(f[k, g] - f[k - 1, g]) / .005, **q, shift_100ms_mm=1e3 * (x[1][0] - x[0][0]), control_100ms_mm=1e3 * (x[2][0] - x[0][0]), shift_end_mm=1e3 * (x[1][1] - x[0][1]), end_after_ms=5. * K))
    P.L.snap_free(C.byref(sp)); return out

def generic(system, seed, m, state0, ctrl, floor, geoms, zadr, xadr, end):
    """plain-MuJoCo version: ctrl(k, d) sets the controls of 5-ms period k; geoms: spheres and capsules whose contact with the floor is watched"""
    import mujoco; G = mujoco.mjtGeom; S = mujoco.mjtState.mjSTATE_INTEGRATION; d = mujoco.MjData(m); mujoco.mj_setState(m, d, state0, S); buf = np.zeros(mujoco.mj_stateSize(m, S)); st, cl = [], []
    def clear(d): z = d.geom_xpos[geoms, 2]; h = np.where(m.geom_type[geoms] == G.mjGEOM_CAPSULE, m.geom_size[geoms, 1], 0.) * np.abs(d.geom_xmat[geoms].reshape(-1, 3, 3)[:, 2, 2]); return z - h - m.geom_size[geoms, 0]
    for k in range(end): mujoco.mj_kinematics(m, d); st.append((mujoco.mj_getState(m, d, buf, S), buf.copy())[1]); cl.append(clear(d)); ctrl(k, d); mujoco.mj_step(m, d)
    cl = np.array(cl); out = []
    for g in range(len(geoms)):
        for k in range(1, end - 21):
            if not cl[k, g] < 0 <= cl[k - 1, g] or -cl[k, g] > .01: continue
            d0 = mujoco.MjData(m); mujoco.mj_setState(m, d0, st[k], S); ctrl(k, d0)
            def setz(d, dz): d.qpos[zadr] += dz - cl[k, g]
            for n in SUB:
                q = first_step(m, d0, geoms[g], .005 / n, setz); x = []
                for dz in (1e-9, -1e-9, 3e-9):
                    mujoco.mj_resetData(m, d); mujoco.mj_setState(m, d, st[k], S); setz(d, dz); m.opt.timestep = .005 / n; y = []
                    for i in range(k, end):
                        ctrl(i, d)
                        for _ in range(n): mujoco.mj_step(m, d)
                        if i in (k + 19, end - 1): y.append(d.qpos[xadr])
                    m.opt.timestep = .005; x.append(y)
                out.append(dict(system=system, seed=seed, onset=f"{k}:{m.geom(geoms[g]).name}", timestep_ms=5 / n, approach_speed_m_s=(cl[k, g] - cl[k - 1, g]) / .005, **q, shift_100ms_mm=1e3 * (x[1][0] - x[0][0]), control_100ms_mm=1e3 * (x[2][0] - x[0][0]), shift_end_mm=1e3 * (x[1][1] - x[0][1]), end_after_ms=5. * (end - k)))
    return out
def humanoid(_, seed):
    """DeepMind's MuJoCo humanoid as shipped (21 motors, 5 ms, capsules and spheres, Euler), stepping forward and falling under smooth random motor commands for 1 s"""
    import mujoco
    m = mujoco.MjModel.from_xml_path(HUM); d = mujoco.MjData(m); mujoco.mj_resetData(m, d); rng = np.random.default_rng([41, seed]); d.qpos[7:] += rng.uniform(-.02, .02, m.nq - 7); d.qvel[0] = .5; S = mujoco.mjtState.mjSTATE_INTEGRATION; s = np.zeros(mujoco.mj_stateSize(m, S)); mujoco.mj_getState(m, d, s, S)
    A = rng.uniform(-.4, .4, (3, m.nu)); w = 2 * np.pi * np.array([1., 2., 3.])[:, None]; ph = rng.uniform(0, 6.28, A.shape); fl = next(g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE)
    def ctrl(k, d): d.ctrl[:] = (A * np.sin(w * k * .005 + ph)).sum(0)
    ge = np.array([g for g in range(m.ngeom) if m.geom_type[g] in (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE) and m.geom_contype[g] | m.geom_conaffinity[g]]); return generic("MuJoCo humanoid", seed, m, s, ctrl, fl, ge, 2, 0, 200)
def g1(_, seed):
    import g1_env as G, g1_policy as Q
    P = G.Problem(seed); a, _i = Q.start_tape(P); r = P.keep(a); T = [P.pose] + [P.target(x) for x in a]
    def ctrl(k, d): t = min(k // 4, len(a) - 1); d.ctrl[:] = T[t] if k % 4 < P.lag[k // 4] else T[t + 1]
    return generic("Unitree G1", seed, P.m, P.snaps[0], ctrl, P.floor, P.feet, 2, 0, int(r.v))
def chain(ev, seed):
    sys.path.insert(0, ROOT + "/tests"); import test_chain as T; o = []
    for M in (12, 24, 48):
        x, use, mx = T.chain(ev, seed, M, 1e-6, 12); k = x[:, 0] > 0; y = x[k]; e = lambda c: float(np.median(np.abs(y[:, c] - y[:, 1]) / np.abs(y[:, 1]).clip(1e-15))) if len(y) else float("nan"); o.append(dict(event=ev, seed=seed, steps=M, pattern_kept=float(k.mean()), rel_error_event=e(2), rel_error_central=e(3), usable_columns=use, max_state_jacobian=float(mx)))
    return o
def confusion():
    import collections, env_wrap as W, mujoco; from stats import write
    c = collections.Counter(); m = W._event("sprint-2m")[1]
    for x in csv.DictReader(open(f"{ROOT}/data/fig1_b_contacts.csv")): c[x["event"], x["kind"], int(x["predicted"]), int(x["actual"])] += 1; c["all", x["kind"], int(x["predicted"]), int(x["actual"])] += 1
    out = []
    for e in (*EV, "all"):
        for kd in ("mesh", "plane"):
            q = {k[2:]: v for k, v in c.items() if k[:2] == (e, kd)}
            for lab, f in (("one", lambda n: n == 1), ("two or more", lambda n: n > 1)): n = sum(v for (p, a), v in q.items() if f(a)); ok = sum(v for (p, a), v in q.items() if f(a) and f(p)); out.append(dict(event=e, pair_kind=kd, true_class=lab, cases=n, correct=ok, recall=ok / n if n else float("nan"), exact_count_correct=sum(v for (p, a), v in q.items() if f(a) and p == a), three_or_more=sum(v for (p, a), v in q.items() if f(a) and a > 2), mujoco=mujoco.__version__, multiccd=int(not m.opt.disableflags & getattr(mujoco.mjtDisableBit, "mjDSBL_MULTICCD", 0)) if hasattr(mujoco.mjtDisableBit, "mjDSBL_MULTICCD") else int(bool(m.opt.enableflags & mujoco.mjtEnableBit.mjENBL_MULTICCD)), disableflags=int(m.opt.disableflags), enableflags=int(m.opt.enableflags)))
    write(f"{ROOT}/data/contact_confusion.csv", out)
def guarded(f, *a):
    try: return globals()[f](*a), None
    except Exception: return [], f"{f} {a}: " + traceback.format_exc()[-600:]
if __name__ == "__main__":
    from stats import write
    c = sys.argv[1]; dev = os.environ.get("DEV"); S = (201,) if dev else EVAL_SEEDS; tag = "smoke_" if dev else ""
    if c == "confusion": confusion(); sys.exit()
    os.nice(19); w = int(sys.argv[2]); J = [("chain", e, s) for s in S[:10] for e in EV] if c == "chain" else [(k, e, s) for k in (sys.argv[3] if len(sys.argv) > 3 else "duck,humanoid,g1").split(",") for s in S for e in (EV if k == "duck" else ("",))]
    R = list(pool([(guarded, j, {}) for j in J], w)); [print(e, flush=True) for _, e in R if e]; rows = [x for o, _ in R for x in o]; f = f"{ROOT}/data/{tag}{'chain_error' if c == 'chain' else 'timestep_cliff'}.csv"
    if c == "timestep" and os.path.exists(f) and not dev: new = {x["system"] for x in rows}; rows += [x for x in csv.DictReader(open(f)) if x["system"] not in new]
    rows.sort(key=lambda x: (str(x.get("system", x.get("event"))), int(x["seed"]))); write(f, rows)
