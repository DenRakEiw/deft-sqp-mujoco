"""Exact Microduck Arena environment for open-loop tapes: reset from the unmodified runner, then a bit-exact C kernel with snapshots.

    P = Problem("sprint-2m", 101)            # event + seed (start perturbation, servo-delay stream, traffic lights)
    r = P.roll(a)                            # a: float32 [n, 14] actions -> Result(status, v, n, ...); v = finish time in 5-ms ticks (continuous)
    P.keep(a)                                # same, and stores a snapshot before every control step in P.snaps
    r = P.roll(b, t0=40)                     # replays from the stored snapshot of step 40
Patches (Table 2): cylinder_wheels, com_finish, max_tip, self_limit [N], ramp [m]. All off = the original simulator, checked in tests/test_core.py.
"""
import copy, ctypes as C, functools, hashlib, os, subprocess, sys, types
from dataclasses import dataclass
import numpy as np, mujoco
import arena.runner as R, arena.actuator as A
from arena.constants import ACTION_SCALE, CTRL_DT, DECIMATION, DEFAULT_POSE
from arena.course import compile_course, ramp_dir
from arena.lights import timetable
from arena.manifest import load_event

EVENTS = ("sprint-2m", "roller-sprint-2m", "hill-climb-1m5", "sock-heist-6m")
TICK = 0.005
STATUS = ("finish", "fall", "caught", "cap", "nan", "selfforce", "stopped")
NJ, RING = 14, A.DELAY_STEPS[1] + 1
assert mujoco.__version__ == "3.10.0" and ACTION_SCALE == 1.0 and DECIMATION == 4 and RING == 7
D, I, P_ = C.c_double, C.c_int, C.c_void_p

class _Act(C.Structure): _fields_ = [(k, D) for k in "KT KT2 R FB FS LM LE LMS LES LMQ LEQ DS AL FV EG MP MC KP VN VD VM".split()]
class Servo(C.Structure): _fields_ = [("ring", D * (RING * NJ)), ("tau", D * NJ), ("vin", D), ("nd", I), ("pad", I)]
class Snap(C.Structure): _fields_ = [("d", P_), ("fl", D * 64), ("s", Servo), ("start", D), ("comstart", D), ("mark", D * 2), ("tip", I), ("pad", I)]
class Pair2(C.Structure): _fields_ = [("e", D * 3), ("n", D * 3), ("kind", I), ("pad", I)]
class _Ctx(C.Structure):
    _fields_ = [("a", _Act), ("qp", I * NJ), ("dv", I * NJ), ("ac", I * NJ), ("NS", I), ("freeq", I), ("trunk", I), ("FH", I), ("steps_max", I), ("floor", I), ("ncourse0", I),
                ("L", D), ("dir", D * 3), ("FG", D), ("TOL", D), ("nlag", I), ("lag", P_), ("mark", P_), ("watch", P_), ("nlight", I), ("nlim", I), ("limq", P_), ("limr", P_),
                ("nf", I), ("fg", P_), ("fnv", P_), ("fvadr", P_), ("fv", P_), ("fnb_adr", P_), ("fnb", P_), ("np", I), ("pg", P_), ("com_finish", I), ("max_tip", I), ("self_limit", D), ("ramp", D)]
_REC = "prog marg sigA sigB low low0 p2 qpos qvel gx gm con vin tau com ncon clip src".split()
class _Rec(C.Structure): _fields_ = [(k, P_) for k in _REC] + [("cap", I)]

@functools.cache
def lib():
    """Compile the kernel once per source version (no -ffast-math, no FMA contraction: results must equal numpy's)."""
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "arena_step.c"); M = os.path.dirname(mujoco.__file__)
    so = f"/tmp/arena_step_{hashlib.sha256(open(src,'rb').read()).hexdigest()[:16]}.so"
    if not os.path.exists(so):
        t = f"{so}.{os.getpid()}"
        subprocess.run(["gcc", "-O2", "-ffp-contract=off", "-shared", "-fPIC", "-I", M + "/include", src, "-o", t, M + "/libmujoco.so.3.10.0", "-lm", "-Wl,-rpath," + M], check=True); os.replace(t, so)
    L = C.CDLL(so)
    L.roll.argtypes = [P_, P_, P_, P_, P_, I, I, I, D, P_, I, P_, P_]; L.snap_init.argtypes = [P_, P_]; L.snap_free.argtypes = [P_]; L.snap_set.argtypes = [P_] * 5; L.snap_copy.argtypes = [P_] * 3
    L.one_step.argtypes = [P_] * 11; L.roll_fb.argtypes = [P_, P_, P_, P_, P_, P_, I, I, I, P_, P_, P_, I, D, D, P_]; L.margin_count.argtypes = [P_]; L.desat_bounds.argtypes = [P_] * 5 + [I, I] + [P_] * 4
    L.work.argtypes = [P_]; L.work.restype = None
    for f in ("snap_init", "snap_free", "snap_set", "snap_copy", "one_step"): getattr(L, f).restype = None
    assert L.sizeof_snap() == C.sizeof(Snap)
    return L

ptr = lambda x: x.ctypes.data_as(P_)
i32 = lambda x: np.ascontiguousarray(x, dtype=np.int32)
f64 = lambda x: np.ascontiguousarray(x, dtype=np.float64)

@dataclass
class Result:
    status: str; v: float | None; n: int; prog: float; selfforce: float
    @property
    def ok(s): return s.status == "finish"
    @property
    def time_s(s): return None if s.v is None else tick(s.v) * TICK

def tick(v): return int(np.ceil(v - 1e-12)) if v == np.floor(v) else int(np.floor(v)) + 1

def _ns(o, **k): n = types.SimpleNamespace(**{x: getattr(o, x) for x in ("keyframe", "joint_rad", "yaw_deg")}); n.__dict__.update(k); return n

def cylinder_wheels(m):
    """A copy of the model whose four 882-vertex tyre meshes are analytic cylinders of the same radius, width and pose."""
    m = copy.copy(m)
    for g in range(m.ngeom):
        if "tire" not in (m.body(m.geom_bodyid[g]).name or "") or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH: continue
        k = m.geom_dataid[g]; V = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]].astype(float)
        j = m.body_jntadr[m.geom_bodyid[g]]; ax = np.zeros(3); mujoco.mju_rotVecQuat(ax, m.jnt_axis[j], _conj(m.geom_quat[g]))  # wheel axis in the geom frame
        jp = np.zeros(3); mujoco.mju_rotVecQuat(jp, m.jnt_pos[j] - m.geom_pos[g], _conj(m.geom_quat[g]))
        h = (V - jp) @ ax; r = np.linalg.norm(V - jp - np.outer(h, ax), axis=1).max(); c = jp + ax * (h.max() + h.min()) / 2; w = (h.max() - h.min()) / 2
        q = np.zeros(4); mujoco.mju_quatZ2Vec(q, ax); p = np.zeros(3); mujoco.mju_rotVecQuat(p, c, m.geom_quat[g]); q2 = np.zeros(4); mujoco.mju_mulQuat(q2, m.geom_quat[g], q)
        m.geom_pos[g] += p; m.geom_quat[g] = q2; m.geom_sameframe[g] = 0; m.geom_type[g] = mujoco.mjtGeom.mjGEOM_CYLINDER; m.geom_dataid[g] = -1
        m.geom_size[g] = [r, w, 0]; m.geom_rbound[g] = np.hypot(r, w); m.geom_aabb[g] = [0, 0, 0, r, r, w]
    return m
def _conj(q): return np.array([q[0], -q[1], -q[2], -q[3]])

@functools.cache
def _event(event, cyl=False):
    mf = load_event(event); m = compile_course(mf); return mf, (cylinder_wheels(m) if cyl else m)

def hull(m, g):
    """Convex-hull vertices of a mesh geom (geom frame), their global ids and neighbour lists, as mjc_PlaneConvex walks them."""
    k = m.geom_dataid[g]; G = m.mesh_graph[m.mesh_graphadr[k]:]; nv, nf = int(G[0]), int(G[1]); ea = G[2:2 + nv]; gid = G[2 + nv:2 + 2 * nv]; el = G[2 + 2 * nv:2 + 3 * nv + 3 * nf]
    V = m.mesh_vert[m.mesh_vertadr[k] + gid].astype(float); nb = []
    for i in range(nv):
        j = ea[i]; q = []
        while el[j] >= 0: q.append(int(el[j])); j += 1
        nb.append(q)
    return V, gid, nb

class Problem:
    def __init__(s, event, seed, com_finish=False, max_tip=99, self_limit=0.0, ramp=0.0, cylinder_wheels=False, lag_seed=None):
        s.event, s.seed, s.L = event, seed, lib(); s.mf, m = _event(event, cylinder_wheels); s.m = m; mf = s.mf
        st = _ns(mf.start, settle_s=0.0); cmd = np.asarray(mf.command, dtype=float)
        class Hold:  # never asked: settle_s = 0
            def act(self, o): raise AssertionError
        sim, _, _ = R._start(types.SimpleNamespace(id=mf.id, start=st), m, [Hold()], [0.0], seed, [cmd]); k = sim.ducks[0]; sv = k.servos; s.sim = sim
        rng = np.random.default_rng(); rng.bit_generator.state = sv.rng.bit_generator.state
        if lag_seed is not None: rng = np.random.default_rng([7919, lag_seed, seed])
        s.NS = round(mf.start.settle_s / CTRL_DT); s.max_steps = round(mf.time_limit_s / CTRL_DT)
        s.lags = i32([int(rng.integers(A.DELAY_STEPS[0], A.DELAY_STEPS[1] + 1)) for _ in range(5 * (s.NS + s.max_steps + 2))])
        c = s.c = _Ctx(); s._keep = []; hold = lambda x: (s._keep.append(x), ptr(x))[1]
        c.a = _Act(A.KT, A.KT**2, A.R, A.FRICTION_BASE, A.FRICTION_STRIBECK, A.LOAD_MOTOR, A.LOAD_EXTERNAL, A.LOAD_MOTOR_STRIBECK, A.LOAD_EXTERNAL_STRIBECK, A.LOAD_MOTOR_QUAD, A.LOAD_EXTERNAL_QUAD,
                   A.DTHETA_STRIBECK, A.ALPHA, A.FRICTION_VISCOUS, A.ERROR_GAIN, A.MAX_PWM, A.MAX_CURRENT, A.KP_FW, A.VIN_NOMINAL, A.VIN_DROP_GAIN, A.VIN_MIN)
        c.qp[:], c.dv[:], c.ac[:] = [int(x) for x in sv.qpos], [int(x) for x in sv.dof], [int(x) for x in sv.act_ids]
        s.qadr, s.dof = np.array(sv.qpos), np.array(sv.dof); s.freeq = c.freeq = int(k.adr.free); c.trunk = int(k.adr.trunk); s.freev = int(m.jnt_dofadr[m.body_jntadr[c.trunk]])
        s.dir = ramp_dir(mf.course.slope_deg); s.len = mf.course.length_m; c.L = s.len; c.dir[:] = list(s.dir); c.NS, c.steps_max = s.NS, s.max_steps
        c.FG = mf.termination.fall_gravity_z; c.FH = round(mf.termination.fall_hold_s / CTRL_DT); c.nlag = len(s.lags); c.lag = hold(s.lags)
        s.reds = ()
        if mf.lights:
            s.reds = timetable(mf.lights, mf.id, seed, s.max_steps); q = R._LightSteps.of(s.reds, round(mf.lights.turn_s / CTRL_DT), s.max_steps); s.mark, s.watch, s.red = q.mark, q.watch, q.red
            c.nlight, c.TOL = 1, mf.lights.tolerance_m; c.mark = hold(np.ascontiguousarray(q.mark, dtype=np.uint8)); c.watch = hold(np.ascontiguousarray(q.watch, dtype=np.uint8))
        J = [j for j in range(m.njnt) if m.jnt_limited[j]]; s.lim_names = [m.joint(j).name for j in J]; c.nlim = len(J); c.limq = hold(i32(m.jnt_qposadr[J])); c.limr = hold(f64(m.jnt_range[J]).ravel()); s.nlim = len(J)
        course = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == "course"]; c.floor = s.floor = next(g for g in course if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE); c.ncourse0 = s.ncourse0 = min(course)
        s.com_finish = c.com_finish = int(com_finish); c.max_tip = max_tip; c.self_limit = self_limit; c.ramp = ramp
        s.geom_name = [f"{m.body(m.geom_bodyid[g]).name}#{g}" for g in range(m.ngeom)]; s.gpose = f64(DEFAULT_POSE)
        s.set_events([], [])
        s.ma = P_(m._address); s.work = mujoco.MjData(m); s.da = P_(s.work._address); s.snaps = (Snap * 1)(); s._n = 0; s._grow(s.NS + 130)
        s.L.snap_set(C.byref(s.snaps[0]), s.ma, P_(sim.data._address), ptr(f64(np.concatenate(sv.targets))), ptr(f64(sv.prev_tau))); s.nroll = 0

    def _grow(s, n):
        if n <= s._n: return
        old, k = s.snaps, s._n; new = (Snap * n)()
        for i in range(k): C.memmove(C.byref(new[i]), C.byref(old[i]), C.sizeof(Snap))
        for i in range(k, n): s.L.snap_init(C.byref(new[i]), s.ma)
        s.snaps, s._n = new, n
    def __del__(s):
        try:
            for i in range(s._n): s.L.snap_free(C.byref(s.snaps[i]))
        except Exception: pass

    def set_events(s, floor_geoms, pairs):
        """Geoms whose floor clearance is tracked and mesh pairs whose distance is tracked (rows of the margin vector)."""
        s.fgeoms, s.pairs = list(floor_geoms), [tuple(p) for p in pairs]; c = s.c; V, adr, nba, nbl = [], [0], [], []
        for g in s.fgeoms:
            v, _, nb = hull(s.m, g); V.append(v); adr.append(adr[-1] + len(v))
            for q in nb: nba.append(len(nbl)); nbl += q + [-1]
        s._ev = [i32(s.fgeoms), i32(np.diff(adr)), i32(adr[:-1]), f64(np.vstack(V) if V else np.zeros((1, 3))), i32(nba or [0]), i32(nbl or [-1]), i32(np.array(s.pairs).ravel() if s.pairs else [0])]
        c.nf, c.np = len(s.fgeoms), len(s.pairs); c.fg, c.fnv, c.fvadr, c.fv, c.fnb_adr, c.fnb, c.pg = [ptr(x) for x in s._ev]; s.nm = s.L.margin_count(C.byref(c))
        nm = [f"{j}.{w}" for j in s.lim_names for w in ("lo", "hi")] + [f"{s.geom_name[g]}.{w}" for g in s.fgeoms for w in ("floor", "floor2", "facet")]
        s.margin_names = nm + [f"{s.geom_name[a]}|{s.geom_name[b]}.{w}" for a, b in s.pairs for w in ("dist", "angle")]
        s.kind = np.array([0] * (2 * s.nlim) + [1, 2, 3] * len(s.fgeoms) + [4, 5] * len(s.pairs))  # 0 joint 1 floor 2 floor2 3 facet 4 pair 5 angle

    def counted(s): o = np.zeros(2, np.int64); s.L.work(ptr(o)); return int(o[0]), int(o[1])          # physics steps and forward passes the kernel has executed so far
    def targets(s, a): return s.gpose + np.asarray(a, dtype=np.float32).astype(np.float64)
    def rec(s, nsub, *want, low0=None, p2=None):
        m = s.m; sh = dict(prog=(nsub,), marg=(nsub, s.nm), sigA=(nsub,), sigB=(nsub,), low=(nsub, max(1, len(s.fgeoms))), qpos=(nsub, m.nq), qvel=(nsub, m.nv), gx=(nsub, m.ngeom, 3), gm=(nsub, m.ngeom, 9),
                          con=(nsub, 50, 4), vin=(nsub,), tau=(nsub, NJ), com=(nsub, 3), ncon=(nsub,), clip=(nsub, NJ), src=(nsub,))
        ty = dict(sigA=np.uint64, sigB=np.uint64, low=np.int32, ncon=np.int32, clip=np.int32, src=np.int32); o = types.SimpleNamespace(r=_Rec()); o.r.cap = nsub
        if "sigA" in want or "sigB" in want: want = set(want) | {"sigA", "sigB"}
        for k in want: x = np.zeros(sh[k], dtype=ty.get(k, np.float64)); setattr(o, k, x); setattr(o.r, k, ptr(x))
        if low0 is not None: o._l = i32(low0); o.r.low0 = ptr(o._l)
        if p2 is not None: o._p = p2; o.r.p2 = C.cast(p2, P_)
        return o
    def roll(s, a, t0=0, cap=1e9, keep=False, rec=None, t1=10**9, T=None, frm=None):
        T = s.targets(a) if T is None else T; out = np.zeros(4); s.nroll += 1
        st = s.L.roll(C.byref(s.c), s.ma, s.da, C.byref(s.snaps[t0] if frm is None else frm), ptr(T), len(T), t0, t1, cap, C.cast(s.snaps, P_) if keep else None, s._n, C.byref(rec.r) if rec is not None else None, ptr(out))
        return Result(STATUS[st], float(out[0]) if st == 0 else None, int(out[1]), float(out[2]), float(out[3]))
    def keep(s, a, t0=0, **k):
        s._grow(len(a) + 8); return s.roll(a, t0, keep=True, **k)
    def snap_state(s, t):
        """(qpos, qvel) of the stored state before control step t"""
        d = mujoco.MjData(s.m); lib_copy(d, s.m, s.snaps[t].d); return d.qpos.copy(), d.qvel.copy()
    def official(s, a):
        """The unmodified Arena runner on this tape: (status, time in s)."""
        class Tape:
            i = -1
            def act(self, o): self.i += 1; return np.asarray(a[min(self.i, len(a) - 1)], dtype=np.float32)
        mf, m = _event(s.event); r = R.run_once(mf, Tape(), s.seed, m); return r.status, r.time_s

def lib_copy(d, m, src):
    f = lib(); f.mj_copyData.argtypes = [P_, P_, P_]; f.mj_copyData.restype = P_; f.mj_copyData(P_(d._address), P_(m._address), P_(src))

def record_policy(event, seed, onnx, vx, noise=0.0, k=0):
    """Closed-loop run of a network (optionally with Gaussian action noise, stream k) in the unmodified runner; returns (status, time_s, float32 action tape incl. the settle)."""
    from arena.policy import load_policy
    pol = load_policy(onnx); rec = []; rng = np.random.default_rng([seed, k])
    class P:
        def act(self, o): u = pol.act(o); u = u if noise == 0 else np.asarray(u + noise * rng.standard_normal(NJ), dtype=np.float32); rec.append(np.array(u, dtype=np.float32)); return u
    mf, m = _event(event); cmd = np.asarray(mf.command, dtype=float).copy(); cmd[0] = vx; r = R.run_once(mf, P(), seed, m, cmd); return r.status, r.time_s, np.array(rec, dtype=np.float32)
