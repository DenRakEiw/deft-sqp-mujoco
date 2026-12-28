"""data/manifest_sha256.json: SHA256 of every input, source file and result, plus software versions. `make_manifest.py check` compares the files with the stored manifest."""
import hashlib, json, os, platform, sys
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); OUT = ROOT + "/data/manifest_sha256.json"
def files():
    for d in ("baselines", "src", "scripts", "tests", "data", "figures", "showreel"):
        for r, s, f in os.walk(f"{ROOT}/{d}"):
            s[:] = sorted(x for x in s if x not in ("__pycache__", "git", "raw_local_v2_backup", "raw_option_b_backup") and not x.startswith("smoke"))
            for x in sorted(f):
                p = os.path.join(r, x)
                if p != OUT and not x.endswith((".pyc", ".tmp")): yield os.path.relpath(p, ROOT).replace(os.sep, "/"), p
HANDS = "/mnt/h/earth/microduck/hand_pilot/"
def external():
    """hand models: used where they lie, not copied"""
    for d in ("mujoco_menagerie/shadow_hand", "faive_gym_oss/assets/faive_hand_p0"):
        for r, _, f in os.walk(HANDS + d):
            for x in sorted(f):
                if x.endswith((".xml", ".stl", ".obj", "LICENSE")): p = os.path.join(r, x); yield "external/" + os.path.relpath(p, HANDS), p
def entry(kp): b = open(kp[1], "rb").read(); return kp[0], dict(sha256=hashlib.sha256(b).hexdigest(), bytes=len(b))
with ThreadPoolExecutor(4) as ex: now = dict(ex.map(entry, (*files(), *external())))
if sys.argv[1:] == ["check"]:
    old = json.load(open(OUT))["files"]; bad = [k for k in sorted(set(old) | set(now)) if old.get(k) != now.get(k)]; print("differences:", bad[:20] or "none", "of", len(old), "files"); sys.exit(bool(bad))
from importlib.metadata import version, distributions
V = {}
for n in ("mujoco", "numpy", "scipy", "onnxruntime", "matplotlib", "highspy", "microduck-arena", "arena"):
    try: V[n] = version(n)
    except Exception: pass
json.dump(dict(eval_seeds=[101, 130], dev_seeds=[201, 230], python=platform.python_version(), platform=platform.platform(), cpu=next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), None), benchmark_cpu=sorted({json.load(open(f"{ROOT}/data/raw/machines/{f}"))["model"] for f in os.listdir(ROOT + "/data/raw/machines")}), packages=V, files=now), open(OUT, "w"), indent=1); print(OUT, len(now), "files", V)
