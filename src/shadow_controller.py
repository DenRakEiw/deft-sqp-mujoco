"""Start controller for the Shadow Hand: an open-loop finger gait (no learning, no feedback). Every finger closes to a cradle and then moves on a sine, neighbouring fingers shifted in phase:
flexion (J3, coupled J0) and spreading (J4) a quarter period apart give circling finger tips, the thumb sweeps in the same rhythm, the wrist stays still. Commands are deliberately not clipped, as in a
learned position policy: values beyond ctrlrange are cut by the simulator. The 16 gait numbers were tuned with a small CMA-ES on development seeds 201..204 only (data/shadow_gait.json)."""
import json, os, sys
import numpy as np
import shadow_env as S
FILE = os.path.dirname(os.path.abspath(__file__)) + "/../data/shadow_gait.json"
NAMES = ("period", "flex", "flex_amp", "curl", "curl_amp", "curl_lead", "spread_amp", "spread_lead", "finger_shift", "thumb_base", "thumb_base_amp", "thumb_flex", "thumb_flex_amp", "thumb_phase", "thumb_curl", "wrist")
X0 = np.array([20, .5, .4, .9, .5, 0, .35, 1.57, 1.0, .3, .5, .9, .4, 0, .4, 0.]); SC = np.array([5, .25, .25, .4, .4, 1., .2, 1., 1., .4, .3, .3, .3, 1.5, .3, .15])
def tape(x):
    """T x 20 commands from the gait numbers"""
    p = dict(zip(NAMES, x)); t = np.arange(S.T); w = 2 * np.pi / max(p["period"], 8.); u = np.zeros((S.T, S.NU)); ramp = np.minimum(1, (t + 1) / 5); n = {k: i for i, k in enumerate(("WRJ2", "WRJ1", "THJ5", "THJ4", "THJ3", "THJ2", "THJ1", "FFJ4", "FFJ3", "FFJ0", "MFJ4", "MFJ3", "MFJ0", "RFJ4", "RFJ3", "RFJ0", "LFJ5", "LFJ4", "LFJ3", "LFJ0"))}
    for i, f in enumerate(("FF", "MF", "RF", "LF")):
        h = w * t + i * p["finger_shift"]; sg = 1 if f in ("FF", "MF") else -1                                  # J4 turns the outer two fingers the other way
        u[:, n[f + "J3"]] = p["flex"] + ramp * p["flex_amp"] * np.sin(h); u[:, n[f + "J0"]] = p["curl"] + ramp * p["curl_amp"] * np.sin(h + p["curl_lead"]); u[:, n[f + "J4"]] = sg * ramp * p["spread_amp"] * np.sin(h + p["spread_lead"])
    h = w * t + p["thumb_phase"]; u[:, n["THJ5"]] = p["thumb_base"] + ramp * p["thumb_base_amp"] * np.sin(h); u[:, n["THJ4"]] = p["thumb_flex"] + ramp * p["thumb_flex_amp"] * np.cos(h); u[:, n["THJ1"]] = p["thumb_curl"]; u[:, n["WRJ1"]] = p["wrist"]; u[:, n["LFJ5"]] = .2
    return u.astype(np.float32)
def numbers(): return np.array([json.load(open(FILE))[k] for k in NAMES])
def start_tape(P, tape=tape, x=None, SC=SC):
    """commands of the gait; if this seed drops the object, small smooth disturbances of the gait numbers are tried until one run is valid (recorded in the info)"""
    x = numbers() if x is None else x; rng = np.random.default_rng([43, P.seed]); own = None
    for k in range(200):
        a = tape(x + (0 if k == 0 else .05 * (1 + k // 40)) * SC * rng.standard_normal(len(x))); P.reset(np.clip(a[0], P.cl, P.ch)); r = P.roll(a); own = own or r.status
        if r.ok: return a, dict(own=own, tries=k + 1)
    raise RuntimeError(f"no valid start on seed {P.seed}")
def cost(x, Ps, tape=tape):
    a = tape(x); c = 0.
    for P in Ps: P.reset(np.clip(a[0], P.cl, P.ch)); r = P.roll(a); c += -r.prog if r.ok else 200 - 10 * r.prog
    return c / len(Ps)
def tune(gens=60, lam=16, seed=0, seconds=80, cls=S.Problem, tape=tape, X0=X0, SC=SC):
    import time
    Ps = [cls(s) for s in range(201, 205)]; rng = np.random.default_rng(seed); n = len(X0); mu = lam // 2; w = np.log(mu + .5) - np.log(np.arange(1, mu + 1)); w /= w.sum(); x, sg, C = X0.copy(), .5, np.eye(n); best = (cost(x, Ps, tape), x); t0 = time.time()
    for g in range(gens):
        A = np.linalg.cholesky(C + 1e-9 * np.eye(n)); Y = rng.standard_normal((lam, n)) @ A.T; F = np.array([cost(x + sg * SC * y, Ps, tape) for y in Y]); o = np.argsort(F)[:mu]; y = w @ Y[o]
        if F[o[0]] < best[0]: best = (F[o[0]], x + sg * SC * Y[o[0]])
        x = x + sg * SC * y; C = .85 * C + .15 * (Y[o].T * w) @ Y[o]; sg *= .97
        if time.time() - t0 > seconds: break
    return best, g + 1
if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../scripts"); from common_run import pool
    R = sorted(pool([(tune, (), dict(seed=s)) for s in range(int(sys.argv[1]))], 4), key=lambda r: r[0][0]); print([round(r[0][0], 1) for r in R], "generations", [r[1] for r in R]); x = R[0][0][1]; json.dump(dict(zip(NAMES, map(float, x))), open(FILE, "w"), indent=1)
