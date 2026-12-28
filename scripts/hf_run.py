"""Runs the method comparisons on identical rented CPU servers (Hugging Face Jobs).
A block holds all methods of one (experiment, task, seed), in random order, plus one repetition of ms_sqp as a speed check; it runs in one process on one server, one run after the other, next to a fixed number of
other blocks. When the queue is empty, free workers repeat ms_sqp runs until the last block has finished, so that the load stays constant to the end.
hf_run.py run <phase> <shard> <shards> <workers>      phases: pilot (every shard runs all blocks, to compare servers), tune1, tune2 (sampling methods), dtune1, dtune2 (derivative-based solvers), bench (tables 1, 3, 4, 4b), long (15 minutes, 11 methods)
Results are packed into tar files and uploaded to the private data set $BENCH_REPO under out/<phase><RUN_TAG>/ (a new RUN_TAG for every new version of the solvers, otherwise the old results are taken for finished runs); a restarted shard first fetches what it has already finished."""
import io, random, sys, tarfile, threading
import common_run as CR
from common_run import *
import multiprocessing as mp
DUCK = ("sprint-2m", "roller-sprint-2m", "hill-climb-1m5", "sock-heist-6m"); CHECK = "loadcheck_hf"
def blocks(phase):
    import run_table1_benchmark as T, tune_baselines as U; B = []; G = ("raw_cma", "raw_sa", "fd_ilqr", "fd_ilqr_speed", "spline_ps", "spline_cma", "desat_sa", "ms_sqp"); H = ("raw_cma", "raw_sa", "fd_ilqr", "fd_ms", "spline_ps", "spline_cma", "desat_sa", "desat_ilqr", "ms_sqp")
    if phase == "pilot":
        for s in (201, 202, 203, 204): B += [[("duck", "smoke_hf", e, s, m, 20.) for m in ("ms_sqp", "raw_cma", "ms_sqp#2")] for e in DUCK[:2]]
        for s in (201, 202): B += [[(r, "smoke_hf", r, s, m, 20.) for m in ("controller", "ms_sqp", "ms_sqp#2")] for r in ("g1", "shadow", "faive")]
    if "tune" in phase: B = [[("tune", m, b, s, c) for c in U.stage(m, int(phase[-1]))] for m in (U.DERIV if phase[0] == "d" else U.SAMPLING) for s in U.DEV for b in U.BENCH]
    if phase == "bench":
        B = [[("duck", "table1", e, s, m, 60.) for m in (*T.METHODS, "ms_sqp#2")] for s in EVAL_SEEDS for e in DUCK]
        for r, exp, n, bud, M in (("g1", "table3_ppo", 20, 60., G), ("shadow", "table4", 20, 45., H), ("faive", "table4b", 15, 45., H)): B += [[(r, exp, r, s, m, bud) for m in ("controller", *M, "ms_sqp#2")] for s in EVAL_SEEDS[:n]]
    if phase == "long": B = [[*(("duck", "table1_long", e, s, m, 900.) for m in T.LONG), ("duck", "table1_long", e, s, "ms_sqp#2", 60.)] for s in EVAL_SEEDS[:15] for e in DUCK]
    r = random.Random(0); r.shuffle(B)
    for i, b in enumerate(B): random.Random(1000 + i).shuffle(b)
    return B
def job(j):
    if j[0] == "tune": import tune_baselines as U; return U.one(*j[1:])
    kind, exp, task, s, m, bud = j; again = m.endswith("#2") or m.startswith("fill"); m0 = "ms_sqp" if again else m; to = CHECK if again and exp != "smoke_hf" else exp; key = (f"{task}_{s}" if kind == "duck" or exp == "smoke_hf" else f"{s}") + f"_{m0}"
    if again: key = f"{exp}__{key}" + (m[4:] if m.startswith("fill") else "") if to == CHECK else key + "_2"
    os.makedirs(f"{ROOT}/data/raw/{to}", exist_ok=True)
    if kind == "duck": return solve_job(to, key, task, s, m0, bud)
    if kind != "g1": os.environ["HAND"] = kind
    import importlib; return importlib.import_module("run_g1_cross_morphology" if kind == "g1" else "run_shadow_manipulation").solve(to, key, s, m0, bud)
def work(jobs, cpus):
    if cpus: os.sched_setaffinity(0, cpus)
    for j in jobs: t = time.time(); k, m = job(j); print(f"{time.strftime('%H:%M:%S')} {time.time() - t:6.1f}s {k}: {m}", flush=True)
class Store:
    """new result files -> one tar file per upload"""
    def __init__(s, phase, shard):
        from huggingface_hub import HfApi
        s.api, s.repo, s.pre = HfApi(), os.environ["BENCH_REPO"], f"out/{phase}{os.environ.get('RUN_TAG', '')}/s{shard:02d}"; s.seen = set(); s.n = 0; s.lock = threading.Lock(); s.raw = f"{ROOT}/data/raw/"
        for f in sorted(s.api.list_repo_files(s.repo, repo_type="dataset")):
            if f.startswith(s.pre + "_"): s.unpack(s.api.hf_hub_download(s.repo, f, repo_type="dataset")); s.n = max(s.n, int(f[:-4].rsplit("_", 1)[1]) + 1)
        s.seen = set(s.files())
    def fetch(s, pre): [s.unpack(s.api.hf_hub_download(s.repo, f, repo_type="dataset")) for f in s.api.list_repo_files(s.repo, repo_type="dataset") if f.startswith(pre)]; s.seen = set(s.files())
    def unpack(s, f):
        with tarfile.open(f) as t: t.extractall(s.raw, filter="data")
    def files(s): return [os.path.relpath(os.path.join(r, x), s.raw) for r, _, F in os.walk(s.raw) for x in F if x.endswith((".json", ".npz", ".err"))]
    def push(s):
        with s.lock:
            F = [f for f in s.files() if f not in s.seen and not (f.endswith(".npz") and not os.path.exists(s.raw + f[:-4] + ".json"))]
            if not F: return
            b = io.BytesIO()
            with tarfile.open(fileobj=b, mode="w") as t: [t.add(s.raw + f, f) for f in F]
            for k in range(8):
                try: s.api.upload_file(path_or_fileobj=b.getvalue(), path_in_repo=f"{s.pre}_{s.n:04d}.tar", repo_id=s.repo, repo_type="dataset"); s.seen |= set(F); s.n += 1; print("uploaded", len(F), "files", flush=True); return
                except Exception as e: print("upload failed:", type(e).__name__, str(e)[:200], flush=True); time.sleep(20 * (k + 1) + random.random() * 20)
def machine():
    r = lambda f: open(f).read(); q = r("/proc/cpuinfo"); g = lambda k: next((l.split(":")[1].strip() for l in q.splitlines() if l.startswith(k)), None); core = {}
    for c in sorted(os.sched_getaffinity(0)):
        try: core.setdefault(r(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").strip(), []).append(c)
        except OSError: core[str(c)] = [c]
    try: quota = r("/sys/fs/cgroup/cpu.max").strip()
    except OSError: quota = None
    return dict(model=g("model name"), family=g("cpu family"), model_no=g("model"), mhz=g("cpu MHz"), avx512="avx512f" in q, cpus=len(os.sched_getaffinity(0)), cores=len(core), quota=quota, load=r("/proc/loadavg").split()[0]), core
def main(phase, shard, shards, workers):
    M, core = machine(); print(json.dumps(M), flush=True); want = os.environ.get("BENCH_CPU")
    if want and want not in str(M["model"]): print("WRONG CPU, wanted", want, flush=True); sys.exit(3)
    os.environ["PAPER_NOSLOT"] = "1"; st = Store(phase, shard) if os.environ.get("BENCH_REPO") else None
    if st and phase in ("tune2", "dtune2"): st.fetch(f"out/{phase[:-1]}1/")                          # stage 2 follows from the results of stage 1
    B = blocks(phase) if phase == "pilot" else blocks(phase)[shard::shards]; cp = mp.get_context("spawn"); pins = [set(c) for c in core.values()] if len(core) >= workers and M["cpus"] <= 16 else [None] * workers; t0 = last = time.time(); print(len(B), "blocks", flush=True)
    os.makedirs(f"{ROOT}/data/raw/machines", exist_ok=True); json.dump(dict(M, phase=phase, shard=shard, workers=workers, blas=os.environ.get("OPENBLAS_CORETYPE")), open(f"{ROOT}/data/raw/machines/{phase}_{shard:02d}.json", "w"))
    q = list(B); run = {}; fill = 0; ref = [j for b in B for j in b if j[-2] == "ms_sqp#2"] if phase in ("bench", "long") else []; ref = ref or [("duck", "smoke_hf" if phase == "pilot" else "tuning", "sprint-2m", 201, "ms_sqp#2", 20.)]
    while q or any(not f for _, f in run.values()):
        for i in range(workers):
            if i in run and not run[i][0].is_alive():
                if run[i][0].exitcode: print("PROCESS FAILED", run[i][0].exitcode, flush=True)
                del run[i]
            if i in run: continue
            if q: j = q.pop(0); f = False
            elif any(not f for _, f in run.values()): k, e, t, s, _, b = ref[(shard + fill) % len(ref)]; j = [(k, e, t, s, f"fill_{shard}_{fill}", min(b, 60.))]; fill += 1; f = True
            else: continue
            p = cp.Process(target=work, args=(j, pins[i])); p.start(); run[i] = p, f
        if st and time.time() - last > 900: st.push(); last = time.time()
        time.sleep(.5)
    for p, f in run.values(): p.terminate()
    [p.join() for p, _ in run.values()]; st and st.push(); print(f"SHARD DONE {phase} {shard}/{shards} after {time.time() - t0:.0f} s", flush=True)
if __name__ == "__main__": main(sys.argv[2], *map(int, sys.argv[3:6]))
