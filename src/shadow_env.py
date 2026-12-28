"""Shadow Hand E3M5 (mujoco_menagerie/shadow_hand/right_hand.xml, Apache-2.0) with a free 60 g ball in plain MuJoCo. The hand file is read where it lies, nothing is copied or changed:
20 position actuators, all with ctrlrange and forcerange, four of them pulling a <fixed> tendon over two finger joints, contact solref "0.005 1".

Task "catch and spin": the object falls a few millimetres into the half closed, upward facing hand and has to be turned about the vertical axis as far as possible (sum of its rotation about the vertical) within T = 40 control steps
(20 ms each, 10 physics steps of 2 ms). A run is valid if the object stays in the hand region at every control step, never moves
faster than VMAX / WMAX, the simulator reports no divergence, and the ball still lies in the hand after the last command has been held for another HOLD steps (without this rule the solvers throw it away in
the last moment). A ball and not an ellipsoid, because MuJoCo solves sphere contacts exactly and ellipsoid contacts only to a tolerance of 1e-6 m, which is noise for small differences.
Same interface as env_wrap.Problem: `v` is the quantity that the solvers minimise, here V0 - angle in degrees (V0 only keeps v positive)."""
import dataclasses, functools, os
import numpy as np, mujoco
import sim_count; sim_count.install()
MENAGERIE = os.environ.get("MENAGERIE_DIR", "/mnt/h/earth/microduck/hand_pilot/mujoco_menagerie"); XML = MENAGERIE + "/shadow_hand/right_hand.xml"
NU, DEC, DT, T = 20, 10, .002, 40; V0 = 1000.; MARGIN = .004
RADIUS = .026; HOLD = 8; MASS = .060; START = (.33, .0, .055)              # radius (m), hold steps, mass (kg), start position of the object (m)
VMAX, WMAX = 2., 60.; REGION = np.array([[.25, .43], [-.075, .075], [.0, .12]]); PALM = np.array([[.27, .42], [-.055, .055], [.01, .085]])   # speed limits (m/s, rad/s), hand region during the run and after the hold (m)
STATE = mujoco.mjtState.mjSTATE_INTEGRATION

@functools.cache
def spec(margin=0.):
    """margin > 0 (gap) makes MuJoCo list object contacts that are still open. That changes the collision results in the last digits, so the physics always runs with 0 and a second model measures the open distances"""
    s = mujoco.MjSpec.from_file(XML); s.option.timestep = DT; b = s.worldbody.add_body(name="object", pos=START); b.add_freejoint(name="object")
    b.add_geom(name="object", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[RADIUS, 0, 0], mass=MASS, condim=6, priority=1, friction=[.7, .01, .003], solref=[.005, 1], solimp=[.5, .99, .0001, .5, 2], margin=0, gap=margin); return s
def model(margin=0.): return spec(margin).compile()

@dataclasses.dataclass
class Result:
    status: str; v: float | None; n: int; prog: float
    @property
    def ok(s): return s.status == "finish"

def turn(q1, q0):
    """vertical component of the rotation vector (world frame) that leads from quaternion q0 to q1. Summed over the control steps it is the scored angle. (The angle about the vertical contained in the
    orientation itself is no usable score: it is undefined when the object lies upside down and winds up there without any spin.)"""
    w, R = np.zeros(3), np.zeros(9); mujoco.mju_subQuat(w, q1, q0); mujoco.mju_quat2Mat(R, q0); return float(R[6:] @ w)

class Problem:
    """Everything that depends on the hand sits in the class attributes, make() and pose(); src/faive_env.py overrides them.
    One seed: object start +-3 mm (x, y), +-2 mm (z) and +-10 deg about the vertical, mass +-10 %, finger joints +-0.03 rad"""
    nu, nj, start, region, palm, tag = NU, 24, START, REGION, PALM, 41
    make = staticmethod(model)
    def __init__(s, seed):
        s.m = m = s.make(); s.mg = s.make(MARGIN); s.dg = mujoco.MjData(s.mg); s.d = d = mujoco.MjData(m); s.seed = seed; s.len = V0; rng = np.random.default_rng([s.tag, seed]); o = m.body("object").id; k = rng.uniform(.9, 1.1); m.body_mass[o] *= k; m.body_inertia[o] *= k; mujoco.mj_setConst(m, d)
        assert m.nu == s.nu and m.nv == s.nj + 6 and m.actuator_ctrllimited.all() and m.actuator_forcelimited.all() and not m.actuator_biasprm[:, [0, 2]].any()
        s.oq, s.ov = m.jnt_qposadr[m.joint("object").id], m.jnt_dofadr[m.joint("object").id]; assert s.ov == s.nj; s.obj = m.geom("object").id
        s.kp, s.cl, s.ch = m.actuator_gainprm[:, 0].copy(), *m.actuator_ctrlrange.T.copy(); s.fl, s.fh = m.actuator_forcerange.T.copy(); s.names = [m.actuator(i).name.removeprefix("rh_A_") for i in range(s.nu)]
        s.hand = [g for g in range(m.ngeom) if g != s.obj and m.geom_contype[g]]; s.pair = {g: i for i, g in enumerate(s.hand)}; s.gname = [m.body(m.geom_bodyid[g]).name.removeprefix("rh_") for g in s.hand]; s.finger = np.array([n[:2] in ("ff", "mf", "rf", "lf", "th", "in", "mi", "ri", "pi") for n in s.gname]); s.tl = np.flatnonzero(m.tendon_limited)
        s.jpert = rng.uniform(-.03, .03, s.nj); s.opert = rng.uniform(-1, 1, 3) * (.003, .003, .002); s.yaw = np.deg2rad(rng.uniform(-10, 10)); s.nroll = 0; s.ns = mujoco.mj_stateSize(m, STATE); s.snaps = np.zeros((T + 2, s.ns)); s.reset(np.zeros(s.nu))
    def pose(s, u0):
        """joint pose that belongs to command u0 (tendon commands split evenly over their two joints), disturbed by the seed"""
        m = s.m; p = np.zeros(s.nj)
        for i in range(s.nu):
            k = m.actuator_trnid[i, 0]; js = [k] if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT else [m.wrap_objid[w] for w in range(m.tendon_adr[k], m.tendon_adr[k] + m.tendon_num[k])]
            for j in js: p[m.jnt_qposadr[j]] = u0[i] / len(js)
        return np.clip(p + s.jpert, m.jnt_range[:s.nj, 0], m.jnt_range[:s.nj, 1])
    def reset(s, u0):
        m, d = s.m, s.d; mujoco.mj_resetData(m, d); d.qpos[:s.nj] = s.pose(u0); d.qpos[s.oq:s.oq + 3] = np.array(s.start) + s.opert; d.qpos[s.oq + 3:s.oq + 7] = [np.cos(s.yaw / 2), 0, 0, np.sin(s.yaw / 2)]; d.ctrl[:] = u0; mujoco.mj_kinematics(m, d); f = np.zeros(6)
        while min(mujoco.mj_geomDistance(m, d, s.obj, g, .01, f) for g in s.hand) < .002: d.qpos[s.oq + 2] += 5e-4; mujoco.mj_kinematics(m, d)      # the object starts at least 2 mm above the hand
        mujoco.mj_forward(m, d); mujoco.mj_getState(m, d, s.snaps[0], STATE)
    def distances(s, qpos, d=None, normals=False):
        """distance of every hand geom to the object at qpos up to the point where the contact force starts (dist - includemargin), MARGIN where it is larger; touching geoms from the contact list of the physics (d) if given. normals: direction hand -> object"""
        g = s.dg; g.qpos[:] = qpos; mujoco.mj_kinematics(s.mg, g); mujoco.mj_comPos(s.mg, g); mujoco.mj_collision(s.mg, g); x = np.full(len(s.hand), MARGIN); n = np.zeros((len(x), 3))
        for (g1, g2), y, f in zip(g.contact.geom[:g.ncon], g.contact.dist[:g.ncon] - g.contact.includemargin[:g.ncon], g.contact.frame[:g.ncon]):
            if s.obj in (g1, g2): q = s.pair[g2 if g1 == s.obj else g1]; y = max(y, 1e-12) if d is not None else y; (x[q] > y) and (x.__setitem__(q, y), n.__setitem__(q, f[:3] if g2 == s.obj else -f[:3]))
        if d is not None:
            for (g1, g2), y in zip(d.contact.geom[:d.ncon], d.contact.dist[:d.ncon] - d.contact.includemargin[:d.ncon]):
                if s.obj in (g1, g2): q = s.pair[g2 if g1 == s.obj else g1]; x[q] = min(x[q], y)
        return (x, n) if normals else x
    def held(s, d): p = d.qpos[s.oq:s.oq + 3]; return bool(((p > s.palm[:, 0]) & (p < s.palm[:, 1])).all()) and any(s.obj in g for g in d.contact.geom[:d.ncon].tolist())
    def bad(s, d):
        if any(d.warning[w].number for w in (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL, mujoco.mjtWarning.mjWARN_BADQACC)): return "diverged"
        p = d.qpos[s.oq:s.oq + 3]; v = d.qvel[s.ov:s.ov + 6]
        if not ((p > s.region[:, 0]) & (p < s.region[:, 1])).all(): return "dropped"
        if np.linalg.norm(v[:3]) > VMAX or np.linalg.norm(v[3:]) > WMAX: return "overspeed"
    def roll(s, a, t0=0, cap=None, rec=None, keep=False, t1=None, frm=None):
        """replays tape a (T x 20 commands in rad, float32) from snapshot t0; `cap` (time limit of the racing tasks) has no meaning here. rec(k, d) is called after every physics step"""
        m, d = s.m, s.d; s.nroll += 1; [setattr(w, "number", 0) for w in d.warning]; mujoco.mj_setState(m, d, s.snaps[t0] if frm is None else frm, STATE); x = s.turn[t0] if t0 and not keep and hasattr(s, "turn") else 0.
        if keep and not t0: s.turn = np.zeros(T + 1)
        elif keep: x = s.turn[t0]
        for t in range(t0, T):
            if keep: mujoco.mj_getState(m, d, s.snaps[t], STATE); s.turn[t] = x
            d.ctrl[:] = a[t]; q = d.qpos[s.oq + 3:s.oq + 7].copy()
            if rec is None: mujoco.mj_step(m, d, nstep=DEC)
            else:
                for k in range(DEC): mujoco.mj_step(m, d); rec(DEC * t + k, d)
            b = s.bad(d)
            if b: return Result(b, None, t + 1, float(t / T * 10))
            x += turn(d.qpos[s.oq + 3:s.oq + 7], q)
        if keep: mujoco.mj_getState(m, d, s.snaps[T], STATE); s.turn[T] = x
        for k in range(T * DEC, (T + HOLD) * DEC):                                   # hold the last command
            mujoco.mj_step(m, d); rec and rec(k, d)
        if s.bad(d) or not s.held(d): return Result("dropped", None, T, 9.9)
        return Result("finish", V0 - float(np.rad2deg(x)), T, float(np.rad2deg(x)))
    def keep(s, a, t0=0): return s.roll(a, t0, keep=True)
    def counted(s): return sim_count.work()

def desat_bounds(P, a):
    """per value the range outside which it has no effect: in every physics step the force is clip(kp clip(u, ctrlrange) + bias, forcerange), constant below lo_k and above hi_k; the union of the active
    windows [lo_k, hi_k] of the 10 physics steps counts. -> lo, hi, use (steps that read it), act (steps in which the value is strictly inside the window), result, parts [ctrl-, force-saturated steps]"""
    NU = P.nu; lo, hi = np.full((T, NU), np.inf), np.full((T, NU), -np.inf); use, act = np.zeros((T, NU), int), np.zeros((T, NU), int); sc, sf = np.zeros((T, NU), int), np.zeros((T, NU), int); mujoco.mj_setState(P.m, P.d, P.snaps[0], STATE); mujoco.mj_fwdPosition(P.m, P.d); L = [P.d.actuator_length.copy()]
    def rec(k, d):                                                                 # after mj_step the lengths in d still belong to the state before it, i.e. to the force of this step
        t = min(k // DEC, T - 1); b = -P.kp * d.actuator_length; l, h = np.clip((P.fl - b) / P.kp, P.cl, P.ch), np.clip((P.fh - b) / P.kp, P.cl, P.ch); w = l < h; u = a[t].astype(float)
        lo[t] = np.where(w, np.minimum(lo[t], l), lo[t]); hi[t] = np.where(w, np.maximum(hi[t], h), hi[t]); use[t] += 1; act[t] += (u > l) & (u < h); sc[t] += (u <= P.cl) | (u >= P.ch); f = P.kp * np.clip(u, P.cl, P.ch) + b; sf[t] += (f <= P.fl) | (f >= P.fh)
    r = P.roll(a, rec=rec); return lo, hi, use, act, r, (sc, sf)

def trace(P, a):
    X = []; r = P.roll(a, rec=lambda k, d: X.append(np.concatenate([d.qpos, d.qvel, d.actuator_force]))); return r, np.array(X)

def desat_shadow(P, a, check=True):
    """moves every value outside its active window to the edge of the window. -> (tape, info); the original comes back if one bit of any state or force differs"""
    # 3e-7 beyond the edge: float32 rounds by up to 1.2e-7 near 3.14 rad
    a = np.asarray(a, np.float32); lo, hi, use, act, r, (sc, sf) = desat_bounds(P, a); u = np.isfinite(lo) & np.isfinite(hi); b = np.where(u, np.clip(a, np.where(u, lo, 0) - 3e-7, np.where(u, hi, 0) + 3e-7), a).astype(np.float32); n = use > 0; N = use.sum()
    info = dict(dead=float((act[n] == 0).mean()), saturated=float(1 - act.sum() / N), ctrl_saturated=float(sc.sum() / N), force_saturated=float(sf.sum() / N), moved=float((a != b).mean()), difference=0., fallback=False)
    if check:
        (x, p), (y, q) = trace(P, a), trace(P, b); info["difference"] = float(np.abs(p - q).max()) if x == y and p.shape == q.shape else float("inf")
        if info["difference"] != 0.: return a, dict(info, fallback=True)
    return b, info
desaturate = desat_shadow
