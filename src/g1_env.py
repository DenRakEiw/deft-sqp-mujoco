"""Unitree G1 (g1_29dof_rev_1_0, 29 actuators) in plain MuJoCo: the model file, armatures, gains, effort limits, start pose and collision settings are read from the installed
mjlab package (Apache-2.0); nothing is copied into this repository.

Task "sprint start": from a disturbed standing pose the pelvis has to cover D metres on flat ground as fast as possible, 50 Hz position targets, 200 Hz physics.
A run fails if anything but the feet touches the ground, the pelvis drops below 0.45 m or a joint turns
faster than SPEED times the rated speed of its motor (20..37 rad/s, g1_constants.py), checked after every physics step. Without the speed rule the solvers win by blowing up the
integrator in the last step before the line (data/raw/g1_invalid_no_speed_limit: pelvis at 27,000 m/s). The target of control step t becomes active after a fixed,
pre-drawn delay of 1..3 substeps, so u[t-1] and u[t] act inside step t. The class has the same interface as env_wrap.Problem (roll, keep, snaps, v in substeps)."""
import dataclasses, functools, importlib.util, os, re, sys, types
import numpy as np, mujoco
import sim_count; sim_count.install()
MJLAB = os.environ.get("MJLAB_DIR", "/mnt/f/hf_duck/mdc-070/.venv/Lib/site-packages/mjlab"); G1 = MJLAB + "/asset_zoo/robots/unitree_g1"
NU, DEC, DT = 29, 4, .005; DIST, HMIN, TMAX = 1.2, .45, 110                      # finish line (m), lowest pelvis height, longest run in control steps
SPEED = float(os.environ.get("G1_SPEED", 1.0))
STATE = mujoco.mjtState.mjSTATE_INTEGRATION; FEET = [f"{s}_foot{i}_collision" for s in ("left", "right") for i in range(1, 8)]

@functools.cache
def constants():
    """g1_constants.py executed as it is, with recording stand-ins for the mjlab configuration classes (importing mjlab itself would pull in torch and warp)"""
    class Cfg:
        def __init__(s, *a, **k): s.__dict__.update(k)
    class Entity(Cfg): InitialStateCfg = Cfg
    def mod(n, **k): m = types.ModuleType(n); m.__dict__.update(k); return m
    def load(n, f): sp = importlib.util.spec_from_file_location(n, f); m = importlib.util.module_from_spec(sp); sys.modules[n] = m; sp.loader.exec_module(m); return m
    from pathlib import Path
    fake = {"mjlab": mod("mjlab", MJLAB_SRC_PATH=Path(MJLAB), __path__=[]), "mjlab.actuator": mod("a", BuiltinPositionActuatorCfg=Cfg), "mjlab.entity": mod("e", EntityArticulationInfoCfg=Cfg, EntityCfg=Entity), "mjlab.utils": mod("u", __path__=[]), "mjlab.utils.spec_config": mod("s", CollisionCfg=Cfg)}
    old = {k: sys.modules.get(k) for k in [*fake, "mjlab.utils.actuator"]}; sys.modules.update(fake)
    try: load("mjlab.utils.actuator", MJLAB + "/utils/actuator.py"); return load("g1_constants", G1 + "/g1_constants.py")
    finally: [sys.modules.pop(k, None) if v is None else sys.modules.__setitem__(k, v) for k, v in old.items()]

def match(table, name): return next((v for k, v in table.items() if re.fullmatch(k, name)), None)

@functools.cache
def model():
    """(model, joint order of the actuators, start pose). Actuators as in mjlab.utils.spec.create_position_actuator, options as in its velocity task."""
    c = constants(); s = mujoco.MjSpec.from_file(G1 + "/xmls/g1.xml"); s.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, .05]); pose = {}
    for j in s.joints:
        if j.type == mujoco.mjtJoint.mjJNT_FREE: continue
        a = [a for a in c.G1_ARTICULATION.actuators if any(re.fullmatch(p, j.name) for p in a.target_names_expr)]; assert len(a) == 1, j.name; a = a[0]; j.armature = a.armature
        u = s.add_actuator(name=j.name, target=j.name); u.trntype = mujoco.mjtTrn.mjTRN_JOINT; u.dyntype = mujoco.mjtDyn.mjDYN_NONE; u.gaintype = mujoco.mjtGain.mjGAIN_FIXED; u.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        u.gainprm[0] = a.stiffness; u.biasprm[1] = -a.stiffness; u.biasprm[2] = -a.damping; u.inheritrange = 0; u.ctrllimited = False; u.forcelimited = True; u.forcerange[:] = [-a.effort_limit, a.effort_limit]; pose[j.name] = match(c.KNEES_BENT_KEYFRAME.joint_pos, j.name) or 0.
    f = c.FULL_COLLISION
    for g in s.geoms:
        if g.name.endswith("_collision"): g.condim = match(f.condim, g.name); g.priority = match(f.priority, g.name) or 0; fr = match(f.friction, g.name); fr and g.friction.__setitem__(0, fr[0])
    s.option.timestep = DT; s.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST; s.option.iterations, s.option.ls_iterations = 100, 50
    m = s.compile(); assert m.nu == NU and m.nv == 35; q = np.zeros(m.nq); q[:7] = [*c.KNEES_BENT_KEYFRAME.pos, 1, 0, 0, 0]
    for i in range(1, m.njnt): q[m.jnt_qposadr[i]] = pose[m.joint(i).name]
    assert [m.actuator(i).trnid[0] for i in range(NU)] == list(range(1, NU + 1)); return m, [m.joint(i + 1).name for i in range(NU)], q

@dataclasses.dataclass
class Result:
    status: str; v: float | None; n: int; prog: float
    @property
    def ok(s): return s.status == "finish"

class Problem:
    """One seed: start joints disturbed by +-0.02 rad, yaw by +-2 deg, robot set down so that its lowest foot capsule touches the floor, delay sequence drawn once."""
    def __init__(s, seed, dist=DIST):
        s.m, s.names, q = model(); m = s.m; s.seed, s.len, s.d = seed, dist, mujoco.MjData(m); rng = np.random.default_rng([31, seed]); q = q.copy(); q[7:] += rng.uniform(-.02, .02, NU); y = np.deg2rad(rng.uniform(-2, 2)); q[3:7] = [np.cos(y / 2), 0, 0, np.sin(y / 2)]
        s.lag = rng.integers(1, 4, TMAX + 2); s.feet = np.array([m.geom(f).id for f in FEET]); s.half, s.rad = m.geom_size[s.feet, 1], m.geom_size[s.feet, 0]; s.floor = m.geom("floor").id; s.pelvis = m.body("pelvis").id
        s.kp, s.kv, s.lim = m.actuator_gainprm[:, 0].copy(), -m.actuator_biasprm[:, 2], m.actuator_forcerange[:, 1].copy(); A = constants(); ac = [A.ACTUATOR_5020, A.ACTUATOR_7520_14, A.ACTUATOR_7520_22, A.ACTUATOR_4010]; s.vlim = SPEED * np.array([next(c.velocity_limit for c in ac if any(np.isclose(x, n * c.reflected_inertia, rtol=1e-9) for n in (1, 2))) for x in m.dof_armature[6:]]); s.q0 = q; s.d.qpos[:] = q; mujoco.mj_kinematics(m, s.d); q[2] -= s.clear(s.d).min(); s.pose = q[7:].copy()
        mujoco.mj_resetData(m, s.d); s.d.qpos[:] = q; s.d.ctrl[:] = s.pose; mujoco.mj_forward(m, s.d); s.x0 = q[0]; s.ns = mujoco.mj_stateSize(m, STATE); s.snaps = np.zeros((TMAX + 2, s.ns)); mujoco.mj_getState(m, s.d, s.snaps[0], STATE); s.nroll = 0; s.up0 = np.zeros(NU)
    def clear(s, d): z = d.geom_xpos[s.feet, 2]; h = s.half * np.abs(d.geom_xmat[s.feet, 8]); sg = np.sign(d.geom_xmat[s.feet, 8]) * h; return np.concatenate([z + sg, z - sg]) - np.tile(s.rad, 2)   # 28 end-point clearances of the foot capsules
    def reset_seen(s, d): return any(d.warning[w].number for w in (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL, mujoco.mjtWarning.mjWARN_BADQACC))   # MuJoCo resets a diverged state silently
    def fast(s, d): return bool((np.abs(d.qvel[6:]) > s.vlim).any())
    def bad(s, d):
        if s.reset_seen(d): return True
        if d.qpos[2] < HMIN or not np.isfinite(d.qpos[2]): return True
        for g1, g2 in d.contact.geom[:d.ncon]:
            if g1 == s.floor and g2 not in s.fs or g2 == s.floor and g1 not in s.fs: return True
        return False
    @functools.cached_property
    def fs(s): return set(s.feet.tolist())
    def target(s, u): return s.pose + np.asarray(u, float)
    def roll(s, a, t0=0, cap=None, rec=None, keep=False, t1=None, frm=None):
        """replays tape a (position offsets in rad, float32) from snapshot t0. rec(k, d) is called after every substep; the kinematics and forces in d then belong to the state before it."""
        m, d = s.m, s.d; s.nroll += 1; [setattr(w, "number", 0) for w in d.warning]; mujoco.mj_setState(m, d, s.snaps[t0] if frm is None else frm, STATE); step = mujoco.mj_step; x = d.qpos[0] - s.x0; T = min(TMAX, 10**9 if cap is None else int(np.ceil(cap / DEC)) + 1) if t1 is None else t1; n = len(a); prev = s.target(a[t0 - 1]) if t0 else s.pose
        for t in range(t0, T):
            if keep: mujoco.mj_getState(m, d, s.snaps[t], STATE)
            tg = s.target(a[min(t, n - 1)]); L = s.lag[t]
            for k in range(DEC):
                d.ctrl[:] = prev if k < L else tg; step(m, d)
                if rec is not None: rec(DEC * t + k, d)
                y = d.qpos[0] - s.x0
                if s.fast(d): return Result("overspeed", None, t + 1, float(y))
                if y >= s.len and not s.reset_seen(d): return Result("finish", DEC * t + k + float((s.len - x) / (y - x)), t + 1, float(y))
                x = y
            prev = tg
            if s.bad(d): return Result("fall", None, t + 1, float(x))
        return Result("time", None, T, float(x))
    def keep(s, a, t0=0): return s.roll(a, t0, keep=True)
    def counted(s): return sim_count.work()

def desat_bounds(P, a):
    """lo, hi: range outside which the value of step t has no effect on any force; act / use: unsaturated / all substeps that read it"""
    n = len(a); lo, hi = np.full((n, NU), np.inf), np.full((n, NU), -np.inf); use, act = np.zeros((n, NU), int), np.zeros((n, NU), int); N = [0]
    def rec(k, d):
        t = k // DEC; t = min(t - 1 if k % DEC < P.lag[t] else t, n - 1)                            # a run that outlasts its tape keeps reading the last value
        N[0] = k + 1; qv = R_q[k]
        if 0 <= t < n: b = -P.kp * qv[0] - P.kv * qv[1]; f = P.kp * d.ctrl + b; lo[t] = np.minimum(lo[t], (-P.lim - b) / P.kp); hi[t] = np.maximum(hi[t], (P.lim - b) / P.kp); use[t] += 1; act[t] += np.abs(f) < P.lim
    R_q = {}
    def pre(k, d): R_q[k + 1] = (d.qpos[7:].copy(), d.qvel[6:].copy()); rec(k, d)
    mujoco.mj_setState(P.m, P.d, P.snaps[0], STATE); R_q[0] = (P.d.qpos[7:].copy(), P.d.qvel[6:].copy()); r = P.roll(a, rec=pre); return lo - P.pose, hi - P.pose, use, act, r

def trace(P, a):
    L = []; r = P.roll(a, rec=lambda k, d: L.append(np.concatenate([d.qpos, d.qvel, d.actuator_force]))); return r, np.array(L)

def desat_g1(P, a, check=True):
    """Moves every value that has no effect to the edge of the active force range. -> (tape, info); the original comes back if one bit of any state or torque differs"""
    a = np.asarray(a, np.float32); lo, hi, use, act, r = desat_bounds(P, a); f = np.float32; l, h = lo.astype(f), hi.astype(f); u = use > 0
    for _ in range(2): l, h = np.nextafter(l, f(-np.inf)), np.nextafter(h, f(np.inf))
    b = np.where(u, np.clip(a, l, h), a).astype(f); info = dict(dead=float((act[u] == 0).mean()), saturated=float(1 - act.sum() / use.sum()), max_abs_before=float(np.abs(a).max()), max_abs_after=float(np.abs(b).max()), difference=0.0, fallback=False)
    if check:
        (x, p), (y, q) = trace(P, a), trace(P, b); info["difference"] = float(np.abs(p - q).max()) if x == y and p.shape == q.shape else float("inf")
        if info["difference"] != 0.0: return a, dict(info, fallback=True)
    return b, info
desaturate = desat_g1
