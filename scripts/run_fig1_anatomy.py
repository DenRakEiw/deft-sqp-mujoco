"""Figure 1: four sources of nonsmoothness, measured on our own baseline runs (eval seeds 101..130).   run_fig1_anatomy.py data <workers> | plot"""
import csv, sys
from common_run import *
import ctypes as C
EV = ("sprint-2m", "roller-sprint-2m", "hill-climb-1m5", "sock-heist-6m"); D = f"{ROOT}/data"

def write(name, head, rows):
    with open(f"{D}/{name}.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(head); w.writerows(rows)

def setup(ev, seed):
    import env_wrap as W, baselines as B
    a, _ = B.start_tape(ev, seed); P = W.Problem(ev, seed); r = P.keep(a); a = a[:r.n]; P.keep(a); return W, P, a, r

def lifted(W, P, t, dz, spare):
    """snapshot of step t with the whole robot raised by dz along the world vertical (nothing else touched)"""
    import mujoco
    P.L.snap_copy(C.byref(spare), P.ma, C.byref(P.snaps[t])); q = mujoco.MjData(P.m); W.lib_copy(q, P.m, spare.d); q.qpos[P.freeq + 2] += dz; P.L.mj_copyData(spare.d, P.ma, W.P_(q._address)); return spare

def cliffs(ev, seed):
    """(a) all contacts with the floor that begin in the last 60 steps: raise the robot at the start of that control step so that the clearance in the first contact substep is
    +-1 nm around zero; how far does the trunk position at the original finish substep jump?"""
    W, P, a, r0 = setup(ev, seed); import mujoco
    gs = [g for g in range(P.ncourse0) if P.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and P.m.geom_contype[g] | P.m.geom_conaffinity[g]]; P.set_events(gs, []); lo = max(P.NS, r0.n - 60); N = 4 * (r0.n - lo); r = P.rec(N, "marg", "prog"); P.roll(a, lo, rec=r); kT = int(np.floor(r0.v - 1e-12)) + 4 * P.NS - 4 * lo
    f = r.marg[:kT + 1, 2 * P.nlim::3]; sp = W.Snap(); P.L.snap_init(C.byref(sp), P.ma); out, cut = [], None; col = 2 * P.nlim
    for g in range(len(gs)):
        for k in range(4, kT - 1):
            if not (f[k, g] < 0 <= f[k - 1, g]): continue
            t = lo + k // 4; o = k % 4; z = P.rec(4 * (r0.n - t), "marg", "prog", "con", "ncon"); K = kT - 4 * (t - lo)
            def run(dz): z.prog[:] = np.nan; P.roll(a, t, frm=lifted(W, P, t, dz, sp), rec=z, t1=r0.n); return z.marg[o, col + 3 * g], z.prog[K]   # nan: fell before the finish
            l, h = 0.0, max(1e-6, -2 * f[k, g] + 1e-6)
            if run(h)[0] <= 0: continue
            for _ in range(60):
                m = (l + h) / 2; c = run(m)[0]
                if c > 0: h = m
                else: l = m
                if h - l < 1e-14: break
            zc = h; (m1, x1), force = run(zc - 1e-9), max([q[3] for q in z.con[o, :z.ncon[o]] if gs[g] in (int(q[0]), int(q[1]))] or [0.]); m2, x2 = run(zc + 1e-9); x3 = run(zc + 3e-9)[1]; v = (f[k, g] - f[k - 1, g]) / .005
            if not np.isfinite([x1, x2, x3]).all(): continue
            out.append((ev, seed, t, o, P.geom_name[gs[g]], (r0.n - t) * 20, v, zc, m1, m2, force, 1e3 * (x2 - x1), 1e3 * (x3 - x2)))
    if out and seed == 101 or ev == "roller-sprint-2m" and seed < 104:
        b = max(out, key=lambda q: abs(q[11])); t, o, zc = b[2], b[3], b[7]; gi = next(i for i in range(len(gs)) if P.geom_name[gs[i]] == b[4]); z = P.rec(4 * (r0.n - t), "marg", "prog"); K = kT - 4 * (t - lo); cut = []
        for dz in np.concatenate([np.linspace(-50e-6, 50e-6, 201), [-1e-9, 1e-9]]): z.prog[:] = np.nan; P.roll(a, t, frm=lifted(W, P, t, zc + dz, sp), rec=z, t1=r0.n); cut.append((ev, seed, t, o, b[4], z.marg[o, col + 3 * gi], 1e3 * z.prog[K]))
    P.L.snap_free(C.byref(sp)); return out, cut or []

def contacts(ev, seed):
    """(b) predicted and actual number of contacts on the baseline run and three disturbed copies"""
    import contact_audit as A; W, P, a, _ = setup(ev, seed); rng = np.random.default_rng([11, seed]); L = []
    for i, s in enumerate((0, 1e-3, 3e-3, 1e-2)): L += [(ev, i, *x) for x in A.audit(P, (a + s * rng.standard_normal(a.shape)).astype(np.float32))]
    return L

def clipping(ev, seed):
    """(c) share of action values without any effect on the motion (steps of 1e-4 rad in both directions), raw and desaturated"""
    import desat; W, P, a, r = setup(ev, seed); b, i = desat.desaturate(P, a); rng = np.random.default_rng([12, seed]); ts = np.sort(rng.choice(np.arange(P.NS, r.n - 3), 24, replace=False)); o = []
    for name, x in (("raw", a), ("desaturated", b)):
        P.keep(x); dead = n = 0
        for t in ts:
            q0 = P.rec(12, "qpos"); P.roll(x, t, rec=q0, t1=t + 3)
            for j in range(14):
                hit = False
                for s in (1, -1): y = x.copy(); y[t, j] += np.float32(s * 1e-4); q = P.rec(12, "qpos"); P.roll(y, t, rec=q, t1=t + 3); hit |= bool((q.qpos != q0.qpos).any())
                dead += not hit; n += 1
        o.append((ev, seed, name, dead, n, dead / n, i["dead"] if name == "raw" else 0.0, i["clipped_updates"], i["max_abs_before"] if name == "raw" else i["max_abs_after"], i["difference"], int(i["fallback"])))
    return o

def facets(seed):
    """(d) change of the wheel spin in one physics step against the wheel angle, tyre mesh and analytic cylinder, everything else fixed"""
    import mujoco; W, P, a, r = setup("roller-sprint-2m", seed); mc = W._event("roller-sprint-2m", True)[1]; tires = [g for g in range(P.ncourse0) if "tire" in P.geom_name[g]]; P.set_events(tires, []); z = P.rec(4 * r.n, "marg", "qpos", "qvel", "con", "ncon"); P.roll(a, rec=z); best = None
    for k in range(4 * P.NS + 20, 4 * r.n - 4):                                # the instant with a load closest to 3 N on a single-point tyre contact
        for g in tires:
            f = [q[3] for q in z.con[k, :z.ncon[k]] if g in (int(q[0]), int(q[1]))]
            if len(f) == 1 and f[0] > 1 and (best is None or abs(f[0] - 3) < best[0]): best = (abs(f[0] - 3), k, g)
    _, k, g = best; j = P.m.body_jntadr[P.m.geom_bodyid[g]]; qa, va = P.m.jnt_qposadr[j], P.m.jnt_dofadr[j]; o = []; th = np.linspace(0, 30, 1801)
    for name, m in (("mesh", P.m), ("cylinder", mc)):
        d = mujoco.MjData(m)
        for w in th:
            mujoco.mj_resetData(m, d); d.qpos[:] = z.qpos[k]; d.qvel[:] = z.qvel[k - 1]; d.qpos[qa] += np.deg2rad(w); v0 = float(d.qvel[va]); mujoco.mj_step(m, d); n = sum(g in (c.geom1, c.geom2) for c in d.contact[:d.ncon]); o.append((seed, k // 4, P.geom_name[g], name, w, d.qvel[va] - v0, n))
    return o

BALL = """<mujoco><option timestep="{dt}" integrator="implicitfast"/><worldbody><geom type="plane" size="1 1 .1"/><body pos="0 0 .1"><freejoint/><geom type="sphere" size=".05" mass=".1"/></body></worldbody></mujoco>"""
def ball():
    """(a, extra) default MuJoCo sphere above a plane, no robot: velocity after ONE step when it starts 1 nm above / 1 nm below contact, for several time steps and approach speeds"""
    import mujoco; o = []
    for dt in (.005, .002, .001, .0005, .0002):
        m = mujoco.MjModel.from_xml_string(BALL.format(dt=dt))
        for v in (.05, .1, .3, 1.0):
            r = []
            for z in (1e-9, -1e-9): d = mujoco.MjData(m); d.qpos[2] = .05 + z; d.qvel[2] = -v; mujoco.mj_step(m, d); r.append(d.qvel[2])
            o.append((dt, v, r[0], r[1], r[1] - r[0], (r[1] - r[0]) / v))
    return o
def call(x): return x[0], globals()[x[0]](*x[1:])
def data(w):
    os.nice(19); jobs = [("cliffs", e, s) for s in EVAL_SEEDS[:12] for e in EV] + [("contacts", e, s) for s in EVAL_SEEDS for e in EV] + [("clipping", e, s) for s in EVAL_SEEDS for e in EV] + [("facets", 101), ("ball",)]; R = {}
    with ProcessPoolExecutor(w) as ex:
        for k, o in ex.map(call, jobs): R.setdefault(k, []).append(o)
    write("fig1_a_cliff_events", "event seed step substep geom ms_before_finish approach_speed_m_s lift_m clearance_minus_m clearance_plus_m onset_force_N jump_mm control_2nm_mm".split(), [x for o, _ in R["cliffs"] for x in o]); write("fig1_a_cliff_cut", "event seed step substep geom clearance_m progress_mm".split(), [x for _, c in R["cliffs"] for x in c])
    write("fig1_a_timestep", "timestep_s approach_speed_m_s v_after_above v_after_below velocity_jump_m_s relative_jump".split(), R["ball"][0])
    write("fig1_b_contacts", "event copy seed step substep geom1 geom2 kind depth_m angle_margin_rad predicted angle_only actual".split(), [x for o in R["contacts"] for x in o]); write("fig1_c_clipping", "event seed tape dead_measured tested share_dead_measured share_dead_ring share_clipped_updates max_abs_action state_difference fallback".split(), [x for o in R["clipping"] for x in o]); write("fig1_d_facets", "seed step geom wheel angle_deg spin_change_rad_s contacts".split(), R["facets"][0])
if __name__ == "__main__":
    if sys.argv[1] == "data": data(int(sys.argv[2]))
    else: import plot_fig1; plot_fig1.main()
