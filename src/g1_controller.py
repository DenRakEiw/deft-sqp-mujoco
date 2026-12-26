"""Closed-loop phase gait for the G1 sprint start: alternating swing/stance offsets on hip, knee and ankle, torso-pitch and roll feedback, foot placement by forward speed, arm swing.
The parameters were chosen on development seeds 201..220 only (scripts/tune_g1_controller.py -> data/g1_controller.json)."""
import json, os
import numpy as np, mujoco
import g1_env as G
BOOST, NB = 3.0, 3   # deliberate torque pulse: during the first NB control steps (60 ms) of every swing the targets of the swing hip, swing knee and both shoulders are pushed BOOST rad further,
# beyond the effort limit. Without it (data/g1_controller_smooth_08m.json) no actuator ever saturates: at the official gains 88 Nm at the hip need 2.2 rad of position error.
FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data/g1_controller.json")
NAMES = ("freq", "first", "lean", "swing_hip", "swing_knee", "push_hip", "push_ankle", "kp_pitch", "kd_pitch", "kv_place", "kp_roll", "kd_roll", "arm", "ankle_fb", "torso")
X0 = np.array([2.2, .12, .15, .7, .9, .4, .3, .8, .10, .15, .6, .10, .4, .3, .1]); SC = np.array([.4, .06, .1, .3, .3, .2, .2, .4, .05, .1, .3, .05, .2, .2, .1])

class Controller:
    def __init__(s, P, x): s.p = dict(zip(NAMES, x)); s.i = {n: k for k, n in enumerate(P.names)}; s.b = P.m.body("torso_link").id
    def act(s, d, t):
        p, i = s.p, s.i; u = np.zeros(G.NU); T = t / 50; R = d.xmat[s.b].reshape(3, 3); pitch, roll = np.arctan2(R[0, 2], R[2, 2]), np.arctan2(R[2, 1], R[2, 2]); wx, wy = d.qvel[3], d.qvel[4]; vx = d.qvel[0]
        up = p["kp_pitch"] * (pitch - p["lean"]) + p["kd_pitch"] * wy; ur = p["kp_roll"] * roll + p["kd_roll"] * wx; ph = p["freq"] * (T - p["first"]); on = T >= p["first"]; arm = []
        for k, (side, sg) in enumerate((("right", -1), ("left", 1))):
            f = (ph + k * .5) % 1.0; act = on and f < .5 and not (k == 1 and ph < .5); sw = np.sin(2 * np.pi * f) if act else 0.; bo = BOOST * (act and f < NB / 50 * p["freq"]); st = 1. - (sw > 0)
            u[i[f"{side}_hip_pitch_joint"]] = -sw * (p["swing_hip"] + p["kv_place"] * vx) + st * on * (p["push_hip"] * (1 if ph > 0 else 0)) + st * up - bo; u[i[f"{side}_knee_joint"]] = sw * p["swing_knee"] + .8 * bo
            u[i[f"{side}_ankle_pitch_joint"]] = st * on * p["push_ankle"] + st * p["ankle_fb"] * up - .3 * sw; u[i[f"{side}_hip_roll_joint"]] = st * ur + (1 - st) * (-ur) ; u[i[f"{side}_ankle_roll_joint"]] = -.5 * st * ur; u[i[f"{side}_shoulder_pitch_joint"]] = p["arm"] * (sw - .5) * on + bo; arm.append(bo)
        u[i["waist_pitch_joint"]] = p["torso"]; u[i["right_shoulder_pitch_joint"]] -= arm[1]; u[i["left_shoulder_pitch_joint"]] -= arm[0]; return u.astype(np.float32)

def run(P, x, noise=0., k=0):
    """closed loop -> (result, tape). Same stepping as Problem.roll."""
    m, d = P.m, P.d; P.nroll += 1; [setattr(w, "number", 0) for w in d.warning]; c = Controller(P, x); mujoco.mj_setState(m, d, P.snaps[0], G.STATE); mujoco.mj_kinematics(m, d); A = []; prev = P.pose; rng = np.random.default_rng([32, P.seed, k]); y = 0.
    for t in range(G.TMAX):
        u = c.act(d, t); u = (u + noise * rng.standard_normal(G.NU)).astype(np.float32) if noise else u; A.append(u); tg = P.target(u)
        for z in range(G.DEC):
            d.ctrl[:] = prev if z < P.lag[t] else tg; mujoco.mj_step(m, d); w = d.qpos[0] - P.x0
            if P.fast(d): return G.Result("overspeed", None, t + 1, float(w)), np.array(A)
            if w >= P.len and not P.reset_seen(d): return G.Result("finish", G.DEC * t + z + float((P.len - y) / (w - y)), t + 1, float(w)), np.array(A)
            y = w
        prev = tg
        if P.bad(d): return G.Result("fall", None, t + 1, float(y)), np.array(A)
    return G.Result("time", None, G.TMAX, float(y)), np.array(A)
def params(): return np.array([json.load(open(FILE))["params"][k] for k in NAMES])
def start_tape(P):
    """(tape, info): the controller's own run, else the first finishing run with action noise (std .01, .02, .04 in turn), as for the duck"""
    x = params(); r, a = run(P, x); i = dict(own=r.status, own_v=r.v, start_noise=0., start_k=0)
    if r.ok: return a, i
    for k in range(600):
        sg = (.01, .02, .04)[k % 3]; r, a = run(P, x, sg, k)
        if r.ok: return a, dict(i, start_noise=sg, start_k=k)
    raise RuntimeError("no finishing start tape")
