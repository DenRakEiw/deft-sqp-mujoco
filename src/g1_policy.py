"""PPO start policy of the G1 (trained by scripts/train_g1_ppo.py, exported to baselines/g1_sprint_ppo.onnx) in our plain-MuJoCo environment, recorded as an open-loop tape."""
import functools, json, os
import numpy as np, mujoco
import g1_env as G
FILE = os.environ.get("G1_ONNX") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "../baselines/g1_sprint_ppo.onnx"); META = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data/g1_policy.json")

@functools.cache
def net():
    import onnxruntime as ort
    o = ort.SessionOptions(); o.intra_op_num_threads = o.inter_op_num_threads = 1; s = ort.InferenceSession(FILE, o, providers=["CPUExecutionProvider"]); m = s.get_modelmeta().custom_metadata_map; f = lambda k: np.array([float(x) for x in m[k].split(",")]); return s, m, f("default_joint_pos"), f("action_scale")

def run(P, vx, noise=0., k=0):
    """closed loop with forward command vx -> (result, tape of target offsets). Same stepping as Problem.roll"""
    s, meta, q0, sc = net(); m, d = P.m, P.d; assert [x.split("/")[-1] for x in meta["joint_names"].split(",")] == list(P.names)
    P.nroll += 1; [setattr(w, "number", 0) for w in d.warning]; e = mujoco.MjData(m); mujoco.mj_setState(m, d, P.snaps[0], G.STATE); prev, u, A, y = P.pose, np.zeros(G.NU), [], 0.; rng = np.random.default_rng([33, P.seed, k]); g = np.zeros(3); qi = np.zeros(4); se = lambda n: e.sensordata[m.sensor(n).adr[0]:][:3]
    for t in range(G.TMAX):
        mujoco.mj_copyData(e, m, d); mujoco.mj_forward(m, e); mujoco.mju_negQuat(qi, d.qpos[3:7]); mujoco.mju_rotVecQuat(g, np.array([0., 0, -1]), qi); R = e.xmat[P.pelvis].reshape(3, 3); yaw = np.arctan2(R[1, 0], R[0, 0])
        o = np.concatenate([se("imu_lin_vel"), se("imu_ang_vel"), g, d.qpos[7:] - q0, d.qvel[6:], u, [vx, 0., np.clip(-.5 * yaw, -.5, .5)]]).astype(np.float32)
        u = s.run(None, {s.get_inputs()[0].name: o[None]})[0][0].astype(float); u = u + noise * rng.standard_normal(G.NU) if noise else u; b = (q0 + sc * u - P.pose).astype(np.float32); A.append(b); tg = P.target(b)
        for z in range(G.DEC):
            d.ctrl[:] = prev if z < P.lag[t] else tg; mujoco.mj_step(m, d); w = d.qpos[0] - P.x0
            if P.fast(d): return G.Result("overspeed", None, t + 1, float(w)), np.array(A)
            if w >= P.len and not P.reset_seen(d): return G.Result("finish", G.DEC * t + z + float((P.len - y) / (w - y)), t + 1, float(w)), np.array(A)
            y = w
        prev = tg
        if P.bad(d): return G.Result("fall", None, t + 1, float(y)), np.array(A)
    return G.Result("time", None, G.TMAX, float(y)), np.array(A)
def start_tape(P):
    """(tape, info) with the command speed chosen on development seeds; if the policy itself does not finish: first finishing run with action noise .05, .1, .2 in turn"""
    vx = json.load(open(META))["command_m_s"]; r, a = run(P, vx); i = dict(own=r.status, own_v=r.v, start_noise=0., start_k=0)
    if r.ok: return a, i
    for k in range(600):
        sg = (.05, .1, .2)[k % 3]; r, a = run(P, vx, sg, k)
        if r.ok: return a, dict(i, start_noise=sg, start_k=k)
    raise RuntimeError("no finishing start tape")
if __name__ == "__main__":
    import sys
    best = None
    for vx in [float(x) for x in sys.argv[1:]] or (1., 1.5, 2., 2.5, 3., 3.5):
        R = []; D = []
        for s in range(201, 221): P = G.Problem(s); r, a = run(P, vx); R.append(r); D.append(G.desat_g1(P, a)[1]) if r.ok else None
        v = [r.v * G.DT for r in R if r.ok]; ok = len(v); print(f"vx {vx}: finished {ok}/20, mean {np.mean(v) if v else float('nan'):.4f} s, saturated {np.mean([x['saturated'] for x in D]) if D else 0:.4f}, dead {np.mean([x['dead'] for x in D]) if D else 0:.4f}, progress of the others {[round(r.prog, 2) for r in R if not r.ok][:8]}", flush=True)
        if v and (best is None or (ok, -np.mean(v)) > best[0]): best = ((ok, -np.mean(v)), vx)
    if best and "G1_ONNX" not in os.environ: json.dump(dict(command_m_s=best[1], dev_seeds=[201, 220], dev_finished=best[0][0], dev_mean_time_s=-best[0][1]), open(META, "w"), indent=1)
