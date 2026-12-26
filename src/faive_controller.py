"""Start gait for the Faive Hand P0, built like shadow_controller.py: open loop, no learning. The four fingers flex and curl on a sine with a phase shift from finger to finger, the thumb circles with its own
phases (the hand has no spreading joints). Commands are not clipped. The 16 numbers were tuned with the same CMA-ES on development seeds 201..204 only (data/faive_gait.json)."""
import json, os, sys
import numpy as np
import shadow_env as S, faive_env as F, shadow_controller as C
FILE = os.path.dirname(os.path.abspath(__file__)) + "/../data/faive_gait.json"
NAMES = ("period", "flex", "flex_amp", "curl", "curl_amp", "curl_lead", "finger_shift", "thumb_base", "thumb_base_amp", "thumb_base_phase", "thumb_side", "thumb_side_amp", "thumb_side_phase", "thumb_curl", "thumb_curl_amp", "thumb_curl_phase")
X0 = np.array([18, .4, .35, .5, .4, 0, .6, 1.1, .4, 0, 0, .4, 1.5, .4, .3, 0.]); SC = np.array([5, .2, .25, .25, .3, 1., .8, .5, .4, 1.5, .5, .4, 1.5, .25, .25, 1.5])
def tape(x):
    p = dict(zip(NAMES, x)); t = np.arange(S.T); w = 2 * np.pi / max(p["period"], 8.); u = np.zeros((S.T, F.NU)); ramp = np.minimum(1, (t + 1) / 5)
    for i in range(4): h = w * t + i * p["finger_shift"]; u[:, 3 + 2 * i] = p["flex"] + ramp * p["flex_amp"] * np.sin(h); u[:, 4 + 2 * i] = p["curl"] + ramp * p["curl_amp"] * np.sin(h + p["curl_lead"])
    for j, k in enumerate(("base", "side", "curl")): u[:, j] = p[f"thumb_{k}"] + ramp * p[f"thumb_{k}_amp"] * np.sin(w * t + p[f"thumb_{k}_phase"])
    return u.astype(np.float32)
def start_tape(P): return C.start_tape(P, tape, np.array([json.load(open(FILE))[k] for k in NAMES]), SC)
if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../scripts"); from common_run import pool
    import faive_controller as M
    R = sorted(pool([(C.tune, (), dict(seed=s, cls=F.Problem, tape=M.tape, X0=X0, SC=SC)) for s in range(int(sys.argv[1]))], 4), key=lambda r: r[0][0]); print([round(float(r[0][0]), 1) for r in R], "generations", [r[1] for r in R]); json.dump(dict(zip(NAMES, map(float, R[0][0][1]))), open(FILE, "w"), indent=1)
