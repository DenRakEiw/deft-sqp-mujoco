"""The four frozen baseline networks (baselines/PROVENANCE.md) and the start tape every optimiser receives."""
import functools, os
import numpy as np
import env_wrap as W
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "baselines")
# speed command chosen on development seeds 201..230 (data/baseline_selection_*.csv); the rest are fallbacks for seeds where the network falls or is caught
NETS = {"sprint-2m": ("sprint-2m.onnx", .4, (.2, 1.0, .7)), "roller-sprint-2m": ("roller-sprint-2m.onnx", 1.4, (.7, 1.0, .5)),
        "hill-climb-1m5": ("hill-climb-1m5.onnx", 1.0, (.7, .2, .4)), "sock-heist-6m": ("sock-heist-6m.onnx", .5, (.45, .55, .4, .6, .65))}
def policy_run(event, seed, vx=None, noise=0.0, k=0): f, v, _ = NETS[event]; return W.record_policy(event, seed, f"{ROOT}/{f}", v if vx is None else vx, noise, k)
@functools.cache
def start_tape(event, seed):
    """(tape, info). The network's own run; if it does not finish on this seed, the first finishing run over the fixed fallback list of commands, then runs with Gaussian action noise
    (stream k = 0, 1, ...; std 0.03, 0.1, 0.2 in turn). The search for a start tape is the same for all methods and not part of their budget."""
    f, v, alt = NETS[event]; st0, t0, a = policy_run(event, seed); info = dict(ppo_status=st0, ppo_time_s=t0, start_vx=v, start_noise=0.0, start_k=0)
    if st0 == "finish": return a, info
    for vx in alt:
        st, t, a = policy_run(event, seed, vx)
        if st == "finish": return a, dict(info, start_vx=vx)
    for k in range(600):
        sg = (.03, .1, .2)[k % 3]; st, t, a = policy_run(event, seed, v, sg, k)
        if st == "finish": return a, dict(info, start_noise=sg, start_k=k)
    raise RuntimeError(f"no finishing start tape: {event} seed {seed}")

def patched_start(event, seed, patch, extra=.35, tries=90):
    """Start tape for a patched simulator (Table 2): the network runs closed loop in the patched physics on a course that is `extra` metres longer (the tape must last
    until the patched finish rule is met); same fallback order as start_tape. -> (tape, info with the result of the network's own run under the patched rules)"""
    import copy, dataclasses, mujoco, arena.runner as R
    P = W.Problem(event, seed, **patch); f, v, alt = NETS[event]; w = patch.get("ramp", 0.0); real = mujoco.mj_step, mujoco.mj_forward; from arena.policy import load_policy; pol = load_policy(f"{ROOT}/{f}"); mf = P.mf; T = mujoco.mjtConstraint
    def fwd(m, d):
        mujoco.mj_fwdPosition(m, d); mujoco.mj_sensorPos(m, d)                             # the network reads the IMU sensors
        for i in range(d.nefc):
            if d.efc_type[i] == T.mjCNSTR_CONTACT_PYRAMIDAL: d.efc_KBIP[i, 1] *= min(1., max(0., -d.contact[d.efc_id[i]].dist / w))
        mujoco.mj_fwdVelocity(m, d); mujoco.mj_sensorVel(m, d); mujoco.mj_fwdActuation(m, d); mujoco.mj_fwdAcceleration(m, d); mujoco.mj_fwdConstraint(m, d); mujoco.mj_sensorAcc(m, d)
    long = dataclasses.replace(mf, course=dataclasses.replace(mf.course, length_m=mf.course.length_m + extra)) if dataclasses.is_dataclass(mf) else mf.model_copy(update=dict(course=mf.course.model_copy(update=dict(length_m=mf.course.length_m + extra))))
    def run(vx, noise=0., k=0):
        rec, rng = [], np.random.default_rng([seed, k])
        class N:
            def act(s, o): u = pol.act(o); u = u if noise == 0 else np.asarray(u + noise * rng.standard_normal(14), dtype=np.float32); rec.append(np.array(u, dtype=np.float32)); return u
        cmd = np.asarray(mf.command, dtype=float).copy(); cmd[0] = vx
        if w: mujoco.mj_step, mujoco.mj_forward = (lambda m, d: (fwd(m, d), mujoco.mj_implicit(m, d))), fwd
        try: R.run_once(long, N(), seed, copy.copy(P.m), cmd)
        finally: mujoco.mj_step, mujoco.mj_forward = real
        a = np.array(rec, dtype=np.float32); return a, P.roll(a)
    a, r = run(v); info = dict(ppo_status=r.status, ppo_v=r.v, start_vx=v, start_noise=0., start_k=0, ppo_selfforce=r.selfforce)
    if r.ok: return a[:r.n], info
    for vx in alt:
        a, r = run(vx)
        if r.ok: return a[:r.n], dict(info, start_vx=vx)
    for k in range(tries):
        sg = (.03, .1, .2)[k % 3]; a, r = run(v, sg, k)
        if r.ok: return a[:r.n], dict(info, start_noise=sg, start_k=k)
    raise RuntimeError("no finishing start tape")
