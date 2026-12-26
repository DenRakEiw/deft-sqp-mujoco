"""Pick checkpoint and speed command on development seeds 201..230 only (never 101..130, never the contest seeds 1..5)."""
import os, sys, json, itertools
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[k] = "1"
import numpy as np
from multiprocessing import get_context
A, B = "/mnt/f/hf_duck/microduck-challenges/", "/mnt/f/hf_duck/mdc-070/"
C = {
 "sprint-2m": ({"exodus1-c-1800": A+"publish-eval-exodus1-c-1800/policy.onnx", "ns1-2175": A+"publish-eval-ns1-2175/policy.onnx"}, [.2, .4, .7, 1.0]),
 "hill-climb-1m5": ({"hrace1-2800": A+"publish-eval-hrace1-2800/policy.onnx", "fade-hill3-2750": A+"publish-eval-fade-hill3-2750/policy.onnx"}, [.2, .4, .7, 1.0]),
 "roller-sprint-2m": ({"hop-ease2-4400": A+"publish-eval-hop-ease2-4400/policy.onnx", "hop3b-4600": A+"publish-eval-hop3b-4600/policy.onnx"}, [.5, .9, 1.3, 1.8]),
 "sock-heist-6m": ({k: B+f"publish-eval-{k}/policy.onnx" for k in ("hr2b-brake-1550", "hr2b-brake-1599", "hr3z-ctrl-1700", "hr4a-coast-1700")}, [.5, .65, .8]),
}
def job(x):
    ev, name, path, vx, sd = x
    import arena.runner as R
    from arena.manifest import load_event
    from arena.course import compile_course
    from arena.policy import load_policy
    g = globals(); key = ("m", ev)
    if key not in g: mm = load_event(ev); g[key] = (mm, compile_course(mm))
    if path not in g: g[path] = load_policy(path)
    mm, model = g[key]; cmd = np.asarray(mm.command, dtype=float).copy(); cmd[0] = vx
    r = R.run_once(mm, g[path], sd, model, cmd); return ev, name, vx, sd, r.status, r.time_s
if __name__ == "__main__":
    evs = sys.argv[2:] or list(C)
    J = [(e, n, p, vx, s) for e in evs for n, p in C[e][0].items() if os.path.exists(p) for vx in C[e][1] for s in range(201, 231)]
    with get_context("spawn").Pool(int(sys.argv[1])) as P: out = P.map(job, J, chunksize=8)
    with open(os.path.dirname(__file__) + "/../data/baseline_selection_" + "_".join(evs) + ".csv", "w") as f:
        f.write("event,checkpoint,vx,seed,status,time_s\n"); [f.write(",".join(str(v) for v in r) + "\n") for r in out]
    for k, g in itertools.groupby(sorted(out, key=lambda r: r[:3]), key=lambda r: r[:3]):
        g = list(g); t = [r[5] for r in g if r[4] == "finish"]; print(k, f"finish {len(t)}/30", f"mean {np.mean(t):.4f}" if t else "")
